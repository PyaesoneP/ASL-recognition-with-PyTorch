/**
 * Main app: camera capture, MediaPipe hand detection, canvas ROI crop, API calls.
 */

class ASLApp {
    constructor() {
        this.video = document.getElementById('video');
        this.overlay = document.getElementById('overlay');
        this.overlayCtx = this.overlay.getContext('2d');
        this.roiBox = document.getElementById('roiBox');
        this.predictionLabel = document.getElementById('predictionLabel');
        this.confidenceFill = document.getElementById('confidenceFill');
        this.confidenceValue = document.getElementById('confidenceValue');
        this.statusIndicator = document.getElementById('statusIndicator');
        this.statusDot = this.statusIndicator.querySelector('.status-dot');
        this.statusText = this.statusIndicator.querySelector('.status-text');
        this.cameraNote = document.getElementById('cameraNote');
        this.cameraText = document.getElementById('cameraText');
        this.letters = new Map([...'ABCDEFGHIJKLMNOPQRSTUVWXYZ'].map((letter) => {
            const item = document.createElement('li');
            item.textContent = letter;
            document.getElementById('alphabet').append(item);
            return [letter, item];
        }));
        this.showLetter(null);

        this.sentence = new SentenceManager();
        this.sentence.onSentenceUpdate = (action, prediction) => this.handleSentenceAction(action, prediction);

        this.mediaPipeHands = null;
        this.camera = null;
        this.ws = null;
        this.isRunning = false;
        this.predictInterval = 100;   // min ms between prediction sends
        this._inflight = false;       // true while a frame awaits a response
        this._lastPredictTs = 0;

        // Stable per-browser session id so the server keeps the same sentence
        // and stability state across WebSocket reconnects (a dropped socket no
        // longer wipes the built-up sentence).
        this.sessionId = this.getOrCreateSessionId();

        this.init();
    }

    getOrCreateSessionId() {
        let id = null;
        try {
            id = localStorage.getItem('asl_session_id');
            if (!id) {
                id = (crypto.randomUUID && crypto.randomUUID()) ||
                    ('s-' + Date.now() + '-' + Math.random().toString(36).slice(2));
                localStorage.setItem('asl_session_id', id);
            }
        } catch (e) {
            // localStorage unavailable (private mode) — fall back to an
            // in-memory id that at least survives reconnects this page load.
            id = 's-' + Date.now() + '-' + Math.random().toString(36).slice(2);
        }
        return id;
    }

    async init() {
        try {
            await this.setupMediaPipe();
            await this.startCamera();
            this.connectWebSocket();
            this.setStatus('ready', 'Ready');
        } catch (err) {
            console.error('Init error:', err);
            const denied = err.name === 'NotAllowedError';
            this.setStatus('error', denied ? 'Camera blocked' : 'Cannot start');
            this.cameraNote.hidden = false;
            this.cameraText.textContent = denied
                ? 'The camera is blocked. Allow it in your browser’s address bar, then reload.'
                : 'Could not start the camera. Check that one is connected and not in use by another app, then reload.';
        }
    }

    setupMediaPipe() {
        return new Promise((resolve, reject) => {
            this.mediaPipeHands = new Hands({
                locateFile: (file) => {
                    return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
                }
            });

            this.mediaPipeHands.setOptions({
                maxNumHands: 1,
                modelComplexity: 1,
                minDetectionConfidence: 0.7,
                minTrackingConfidence: 0.5
            });

            this.mediaPipeHands.onResults((results) => {
                this.onMediaPipeResults(results);
            });

            resolve();
        });
    }

    startCamera() {
        return new Promise((resolve, reject) => {
            this.camera = new Camera(this.video, {
                onFrame: async () => {
                    if (this.mediaPipeHands && this.isRunning) {
                        await this.mediaPipeHands.send({ image: this.video });
                    }
                },
                width: 640,
                height: 480
            });
            this.camera.start()
                .then(() => {
                    this.isRunning = true;
                    this.cameraNote.hidden = true;
                    this.setStatus('ready', 'Camera active');
                    resolve();
                })
                .catch(reject);
        });
    }

    onMediaPipeResults(results) {
        this.overlay.width = this.video.videoWidth;
        this.overlay.height = this.video.videoHeight;

        this.overlayCtx.clearRect(0, 0, this.overlay.width, this.overlay.height);

        if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
            const landmarks = results.multiHandLandmarks[0];

            drawConnectors(this.overlayCtx, landmarks, HAND_CONNECTIONS, {
                color: '#ffffff',
                lineWidth: 3
            });
            drawLandmarks(this.overlayCtx, landmarks);

            this.roiBox.classList.add('active');
            this.setStatus('detecting', 'Reading your hand');

            const bbox = this.getBounds(landmarks);
            this.updateROIPosition(bbox);

            // Pace predictions by wall-clock time AND gate on an in-flight
            // request: never send a new frame until the previous one has been
            // answered. The old frame-count modulo assumed 60fps (MediaPipe
            // often runs 15-30fps) and sent regardless of server readiness, so
            // on a slow round-trip frames piled up in the socket buffer and the
            // server processed seconds-stale frames — the "slow to detect" lag.
            const now = performance.now();
            if (!this._inflight && now - this._lastPredictTs >= this.predictInterval) {
                this._lastPredictTs = now;
                this.cropAndPredict(bbox);
            }
        } else {
            this.roiBox.classList.remove('active');
            this.setStatus('ready', 'Looking for a hand');
            this.showLetter(null);
            this.confidenceFill.style.width = '0%';
            this.confidenceFill.className = 'confidence-fill';
            this.confidenceValue.textContent = '0%';
        }
    }

    getBounds(landmarks) {
        const xs = landmarks.map(l => l.x);
        const ys = landmarks.map(l => l.y);
        const min_x = Math.min(...xs);
        const max_x = Math.max(...xs);
        const min_y = Math.min(...ys);
        const max_y = Math.max(...ys);

        const w = max_x - min_x;
        const h = max_y - min_y;
        const padding = 0.25;

        const cx = (min_x + max_x) / 2;
        const cy = (min_y + max_y) / 2;
        const size = Math.max(w, h) * (1 + padding);

        return {
            x: cx - size / 2,
            y: cy - size / 2,
            w: size,
            h: size
        };
    }

    updateROIPosition(bbox) {
        // The video + overlay are CSS-mirrored (transform: scaleX(-1)) for a
        // selfie view, but this box element is not. MediaPipe landmarks are in
        // un-mirrored image space, so flip x here to line the box up with the
        // hand as the user sees it.
        const leftPct = (1 - bbox.x - bbox.w) * 100;
        const topPct = bbox.y * 100;
        const widthPct = bbox.w * 100;
        const heightPct = bbox.h * 100;

        this.roiBox.style.left = leftPct + '%';
        this.roiBox.style.top = topPct + '%';
        this.roiBox.style.width = widthPct + '%';
        this.roiBox.style.height = heightPct + '%';
    }

    cropAndPredict(bbox) {
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');
        const vw = this.video.videoWidth;
        const vh = this.video.videoHeight;

        // bbox is a square in NORMALISED coords. Scaling each side by its own
        // axis (w*vw, h*vh) yields a NON-square pixel rect on a 4:3 camera, and
        // drawImage would stretch it into 224x224 — squishing the hand ~33%.
        // Training crops are square in PIXELS (square source images), so build a
        // square pixel crop here too: side = the larger pixel extent, centred on
        // the hand and clamped so the square stays intact at frame edges.
        const cxPx = (bbox.x + bbox.w / 2) * vw;
        const cyPx = (bbox.y + bbox.h / 2) * vh;
        let side = Math.min(Math.max(bbox.w * vw, bbox.h * vh) | 0, vw, vh);

        if (side <= 0) return;

        let x = Math.round(cxPx - side / 2);
        let y = Math.round(cyPx - side / 2);
        x = Math.max(0, Math.min(x, vw - side));
        y = Math.max(0, Math.min(y, vh - side));

        canvas.width = 224;
        canvas.height = 224;

        ctx.drawImage(this.video, x, y, side, side, 0, 0, 224, 224);

        canvas.toBlob((blob) => {
            if (blob) {
                const reader = new FileReader();
                reader.onload = () => {
                    const base64 = reader.result;
                    this.sendPrediction(base64);
                };
                reader.readAsDataURL(blob);
            }
        }, 'image/jpeg', 0.8);
    }

    sendPrediction(imageBase64) {
        // Send frames over the WebSocket so the server's SentenceBuilder runs
        // and writes letters. The old HTTP /api/predict path never built the
        // sentence, so letters were never committed.
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({
                action: 'predict',
                image: imageBase64,
                session_id: this.sessionId,
            }));
            this._wsWarned = false;
            // Block further sends until the response arrives (see the gate in
            // onMediaPipeResults). A watchdog clears the flag if a response is
            // lost, so a dropped frame can't wedge predictions permanently.
            this._inflight = true;
            clearTimeout(this._inflightTimer);
            this._inflightTimer = setTimeout(() => { this._inflight = false; }, 2000);
        } else {
            this._inflight = false;
            if (!this._wsWarned) {
                this._wsWarned = true;   // warn once per disconnected stretch
                console.warn('ASL: dropping frames — prediction WebSocket is not open.');
            }
        }
    }

    clearInflight() {
        this._inflight = false;
        clearTimeout(this._inflightTimer);
    }

    // The big letter, and its place in the alphabet. "space" and "del" are words.
    showLetter(sign) {
        if (sign === this._sign) return;
        this._sign = sign;
        this.predictionLabel.textContent = sign === 'del' ? 'delete' : sign || '—';
        this.predictionLabel.className = 'letter' + (!sign ? ' none' : sign.length > 1 ? ' word' : '');
        this.letters.forEach((item, letter) => item.classList.toggle('on', letter === sign));
    }

    updatePrediction(data) {
        if (data.prediction && data.prediction !== 'nothing' && data.prediction !== 'error') {
            this.showLetter(data.prediction);
            const pct = Math.round((data.confidence || 0) * 100);
            this.confidenceFill.style.width = pct + '%';
            this.confidenceValue.textContent = pct + '%';

            // Signal-level class drives colour via CSS (no inline gradients).
            const level = pct > 70 ? 'high' : pct > 40 ? 'med' : 'low';
            this.confidenceFill.className = 'confidence-fill ' + level;
        } else {
            this.showLetter(null);
            this.confidenceFill.style.width = '0%';
            this.confidenceFill.className = 'confidence-fill';
            this.confidenceValue.textContent = '0%';
        }
    }

    connectWebSocket() {
        const wsUrl = `${this.getWsUrl()}/api/stream`;
        this.ws = new WebSocket(wsUrl);

        this.ws.onopen = () => {
            console.log('WebSocket connected');
        };

        this.ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            this.clearInflight();   // response received — allow the next frame
            if (data.type === 'prediction') {
                this.updatePrediction(data);                     // label + confidence bar
                if (typeof data.sentence === 'string') {
                    this.sentence.updateFromServer(data.sentence); // committed letters
                }
            } else if (data.type === 'sentence') {
                this.sentence.updateFromServer(data.sentence || '');
            }
        };

        this.ws.onclose = () => {
            this.clearInflight();   // don't wedge predictions across a reconnect
            console.log('WebSocket disconnected, reconnecting in 3s...');
            setTimeout(() => this.connectWebSocket(), 3000);
        };

        this.ws.onerror = (err) => {
            console.error('WebSocket error:', err);
        };
    }

    getWsUrl() {
        const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        return `${proto}//${window.location.host}`;
    }

    handleSentenceAction(action, prediction) {
        // Route control actions (clear/space/del) over the same WebSocket and
        // session_id as predictions, so they operate on the sentence actually
        // being built. The old HTTP path used a separate "default" session, so
        // clearing/deleting never touched the streamed sentence.
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({ action, session_id: this.sessionId }));
        } else {
            console.warn('ASL: control action dropped — WebSocket is not open.');
        }
    }

    setStatus(state, text) {
        // Guard against re-setting the same state — otherwise assigning
        // className every frame restarts the LED pulse animation.
        if (this._statusState === state && this._statusText === text) return;
        this._statusState = state;
        this._statusText = text;
        this.statusDot.className = 'status-dot ' + state;
        this.statusText.textContent = text;
    }
}

function drawLandmarks(ctx, landmarks) {
    for (let i = 0; i < landmarks.length; i++) {
        const x = landmarks[i].x * ctx.canvas.width;
        const y = landmarks[i].y * ctx.canvas.height;
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, 2 * Math.PI);
        ctx.fillStyle = '#ff6a55';
        ctx.fill();
    }
}

const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17]
];

document.addEventListener('DOMContentLoaded', () => {
    window.app = new ASLApp();
});
