/**
 * Sentence display and keyboard controls for ASL Recognition app.
 */

class SentenceManager {
    constructor() {
        this.sentenceBox = document.getElementById('sentenceBox');
        this.btnClear = document.getElementById('btnClear');
        this.btnSpace = document.getElementById('btnSpace');
        this.btnDel = document.getElementById('btnDel');
        this.placeholder = 'Start signing to build a sentence…';

        this.bindEvents();
    }

    bindEvents() {
        this.btnClear.addEventListener('click', () => {
            this.clear();
        });

        this.btnSpace.addEventListener('click', () => {
            this.addSpace();
        });

        this.btnDel.addEventListener('click', () => {
            this.deleteLast();
        });

        document.addEventListener('keydown', (e) => {
            if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

            // Leave shortcuts alone (Ctrl+C copies, it must not clear), and let
            // Space press a focused button or link.
            if (e.ctrlKey || e.metaKey || e.altKey) return;
            if (e.key === ' ' && e.target.closest('button, a')) return;

            if (e.key === ' ') {
                e.preventDefault();
                this.addSpace();
            } else if (e.key === 'Backspace') {
                e.preventDefault();
                this.deleteLast();
            } else if (e.key === 'c' || e.key === 'C') {
                e.preventDefault();
                this.clear();
            }
        });
    }

    display(text) {
        if (!text || text.trim() === '') {
            this.sentenceBox.textContent = this.placeholder;
            this.sentenceBox.classList.add('empty');
        } else {
            this.sentenceBox.textContent = text;
            this.sentenceBox.classList.remove('empty');
        }
    }

    clear() {
        this._lastText = '';
        this.display('');            // placeholder + .empty class (no inline colour)
        if (this.onSentenceUpdate) {
            this.onSentenceUpdate('clear', '');
        }
    }

    addSpace() {
        if (this.onSentenceUpdate) {
            this.onSentenceUpdate('space', '');
        }
    }

    deleteLast() {
        if (this.onSentenceUpdate) {
            this.onSentenceUpdate('del', '');
        }
    }

    updateFromServer(sentence) {
        const prev = this._lastText || '';
        const next = sentence || '';
        if (next === prev) return;   // unchanged — skip redundant DOM writes
        this._lastText = next;
        this.display(next);

        // Flash only when a non-space character was appended (a real letter
        // commit), not when a space is added or text is deleted.
        const added = next.length > prev.length ? next.slice(prev.length) : '';
        if (added.trim() !== '') {
            this.sentenceBox.classList.add('committed');
            clearTimeout(this._commitTimer);
            this._commitTimer = setTimeout(
                () => this.sentenceBox.classList.remove('committed'), 450);
        }
    }
}
