const chat = document.getElementById('chat');
const heroSection = document.getElementById('heroSection');
const form = document.getElementById('chatForm');
const question = document.getElementById('question');
const sendBtn = document.getElementById('sendBtn');
const trace = document.getElementById('trace');
const traceCount = document.getElementById('traceCount');
const sourceUsed = document.getElementById('sourceUsed');
const kbBar = document.getElementById('kbBar');
const docsCount = document.getElementById('docsCount');
const docsList = document.getElementById('docsList');

// Per-browser session token for isolated document uploads & history
function getSessionId() {
  const key = 'cognito-session-id';
  try {
    let sid = localStorage.getItem(key);
    if (!sid || !/^[a-zA-Z0-9_-]{8,64}$/.test(sid) || sid.toLowerCase() === 'shared') {
      sid = (window.crypto && crypto.randomUUID)
        ? crypto.randomUUID()
        : `sess_${Date.now()}_${Math.random().toString(36).slice(2, 12)}`;
      localStorage.setItem(key, sid);
    }
    return sid;
  } catch (_) {
    return `sess_${Date.now()}_${Math.random().toString(36).slice(2, 12)}`;
  }
}

const sessionId = getSessionId();

// Theme switcher (Dark / Paper)
const themeDarkBtn = document.getElementById('themeDark');
const themePaperBtn = document.getElementById('themePaper');

function applyTheme(mode) {
  const isPaper = mode === 'paper';
  document.documentElement.classList.toggle('theme-paper', isPaper);
  themeDarkBtn.classList.toggle('is-active', !isPaper);
  themePaperBtn.classList.toggle('is-active', isPaper);
  themeDarkBtn.setAttribute('aria-pressed', String(!isPaper));
  themePaperBtn.setAttribute('aria-pressed', String(isPaper));
  try {
    localStorage.setItem('cognito-theme', mode);
  } catch (_) {}
}

applyTheme((() => {
  try {
    return localStorage.getItem('cognito-theme') === 'paper' ? 'paper' : 'dark';
  } catch (_) {
    return 'dark';
  }
})());

themeDarkBtn.addEventListener('click', () => applyTheme('dark'));
themePaperBtn.addEventListener('click', () => applyTheme('paper'));

// Slide-over drawers (Trace & Docs)
const traceDrawer = document.getElementById('traceDrawer');
const traceBackdrop = document.getElementById('traceBackdrop');
const docsDrawer = document.getElementById('docsDrawer');
const docsBackdrop = document.getElementById('docsBackdrop');

function openTrace() {
  closeDocs();
  traceDrawer.classList.add('is-open');
  traceDrawer.setAttribute('aria-hidden', 'false');
  traceBackdrop.classList.remove('hidden');
}

function closeTrace() {
  traceDrawer.classList.remove('is-open');
  traceDrawer.setAttribute('aria-hidden', 'true');
  traceBackdrop.classList.add('hidden');
}

function openDocs() {
  closeTrace();
  docsDrawer.classList.add('is-open');
  docsDrawer.setAttribute('aria-hidden', 'false');
  docsBackdrop.classList.remove('hidden');
}

function closeDocs() {
  docsDrawer.classList.remove('is-open');
  docsDrawer.setAttribute('aria-hidden', 'true');
  docsBackdrop.classList.add('hidden');
}

document.getElementById('toggleTrace').addEventListener('click', openTrace);
document.getElementById('closeTrace').addEventListener('click', closeTrace);
traceBackdrop.addEventListener('click', closeTrace);

document.getElementById('toggleDocs').addEventListener('click', openDocs);
document.getElementById('closeDocs').addEventListener('click', closeDocs);
docsBackdrop.addEventListener('click', closeDocs);

function escapeHtml(s = '') {
  return String(s).replace(/[&<>'"]/g, (c) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    "'": '&#39;',
    '"': '&quot;',
  }[c]));
}

// Lightweight XSS-safe Markdown renderer
function renderMarkdown(raw = '') {
  const escaped = escapeHtml(raw);
  const codeBlocks = [];
  let text = escaped.replace(/```([\s\S]*?)```/g, (_, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code>${code.trim()}</code></pre>`);
    return `@@CODEBLOCK_${idx}@@`;
  });

  const lines = text.split('\n');
  const html = [];
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) { html.push('</ul>'); inUl = false; }
    if (inOl) { html.push('</ol>'); inOl = false; }
  };

  const inline = (s) =>
    s
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/\*([^*]+)\*/g, '<em>$1</em>');

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      closeLists();
      continue;
    }
    if (trimmed.startsWith('@@CODEBLOCK_')) {
      closeLists();
      html.push(trimmed);
      continue;
    }
    if (trimmed.startsWith('### ')) {
      closeLists();
      html.push(`<h4>${inline(trimmed.slice(4))}</h4>`);
    } else if (trimmed.startsWith('## ') || trimmed.startsWith('# ')) {
      closeLists();
      const title = trimmed.replace(/^#+\s+/, '');
      html.push(`<h3>${inline(title)}</h3>`);
    } else if (/^[-*]\s+/.test(trimmed)) {
      if (inOl) { html.push('</ol>'); inOl = false; }
      if (!inUl) { html.push('<ul>'); inUl = true; }
      html.push(`<li>${inline(trimmed.replace(/^[-*]\s+/, ''))}</li>`);
    } else if (/^\d+\.\s+/.test(trimmed)) {
      if (inUl) { html.push('</ul>'); inUl = false; }
      if (!inOl) { html.push('<ol>'); inOl = true; }
      html.push(`<li>${inline(trimmed.replace(/^\d+\.\s+/, ''))}</li>`);
    } else {
      closeLists();
      html.push(`<p>${inline(trimmed)}</p>`);
    }
  }
  closeLists();

  let out = html.join('');
  codeBlocks.forEach((block, idx) => {
    out = out.replace(`@@CODEBLOCK_${idx}@@`, block);
  });
  return out;
}

function renderTrace(items = []) {
  traceCount.textContent = String(items.length);
  if (!items.length) {
    trace.innerHTML = '<div class="empty font-meta">No trace recorded.</div>';
    return;
  }
  trace.innerHTML = items
    .map((x, idx) => {
      const num = String(idx + 1).padStart(2, '0');
      return `<div class="trace-item"><span style="opacity:0.55">${num}</span> — ${escapeHtml(x)}</div>`;
    })
    .join('');
}

function addMessage(role, text, source = '', citations = [], msgTrace = [], scroll = true) {
  heroSection.classList.add('is-compact');

  const wrap = document.createElement('article');
  wrap.className = `message ${role}`;

  const bodyHtml = role === 'user' ? escapeHtml(text) : renderMarkdown(text);
  const label = role === 'user' ? 'YOU' : 'COGNITO';

  const citeHtml = citations.length
    ? citations
        .map((c) =>
          c.url
            ? `<a class="cite-link font-meta" href="${escapeHtml(c.url)}" target="_blank" rel="noopener">${escapeHtml(c.title)}</a>`
            : `<span class="cite-link font-meta">${escapeHtml(c.title)}</span>`
        )
        .join('')
    : '';

  const footerHtml =
    role === 'assistant' && (source || citations.length || msgTrace.length)
      ? `<div class="message-footer">
          ${source ? `<span class="source-pill font-meta">${escapeHtml(source)}</span>` : ''}
          ${citeHtml}
          ${msgTrace.length ? `<button type="button" class="trace-inline-btn font-meta">View trace (${msgTrace.length}) →</button>` : ''}
        </div>`
      : '';

  wrap.innerHTML = `
    <div class="message-meta font-meta"><span>${label}</span></div>
    <div class="message-body">${bodyHtml}</div>
    ${footerHtml}
  `;

  const inlineTraceBtn = wrap.querySelector('.trace-inline-btn');
  if (inlineTraceBtn) {
    inlineTraceBtn.addEventListener('click', () => {
      renderTrace(msgTrace);
      sourceUsed.textContent = source || '—';
      openTrace();
    });
  }

  chat.appendChild(wrap);
  if (scroll) {
    wrap.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }
}

async function refreshDocuments() {
  try {
    const res = await fetch('/api/documents', {
      headers: { 'X-Session-Id': sessionId },
    });
    if (!res.ok) return;
    const data = await res.json();
    const docs = data.documents || [];
    docsCount.textContent = String(docs.length);

    if (!docs.length) {
      kbBar.textContent = 'No documents indexed yet — click "+ Upload Docs" below to add a file (max 10 MB).';
      docsList.innerHTML = '<div class="empty font-meta">No documents indexed yet.</div>';
      return;
    }

    const summary = docs.map((d) => `${d.name} (${d.chunks} chunks)`).join(' · ');
    kbBar.textContent = `Indexed (${docs.length}): ${summary}`;
    docsList.innerHTML = docs
      .map(
        (d, idx) =>
          `<div class="trace-item"><span style="opacity:0.55">${String(idx + 1).padStart(2, '0')}</span> — ${escapeHtml(d.name)} <span style="opacity:0.6">(${d.chunks} chunks)</span></div>`
      )
      .join('');
  } catch (_) {}
}

async function loadHistory() {
  try {
    const res = await fetch('/api/history', {
      headers: { 'X-Session-Id': sessionId },
    });
    if (!res.ok) return;
    const data = await res.json();
    const items = data.history || [];
    if (!items.length) return;

    for (const item of items) {
      addMessage('user', item.question, '', [], [], false);
      addMessage(
        'assistant',
        item.answer,
        item.source_used,
        item.citations || [],
        item.trace || [],
        false
      );
    }
    const last = items[items.length - 1];
    renderTrace(last.trace || []);
    sourceUsed.textContent = last.source_used || '—';
    chat.lastElementChild?.scrollIntoView({ block: 'end' });
  } catch (_) {}
}

async function askAgent(q) {
  addMessage('user', q);
  question.value = '';
  question.style.height = 'auto';
  renderTrace(['Running LangGraph workflow…']);
  sourceUsed.textContent = 'Running';
  sendBtn.disabled = true;

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Session-Id': sessionId,
      },
      body: JSON.stringify({ question: q }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Request failed');

    const msgTrace = data.trace || [];
    addMessage('assistant', data.answer, data.source_used, data.citations || [], msgTrace);
    renderTrace(msgTrace);
    sourceUsed.textContent = data.source_used || '—';
  } catch (e) {
    addMessage('assistant', `Error: ${e.message}`, 'error');
    renderTrace(['Request failed']);
    sourceUsed.textContent = 'Error';
  } finally {
    sendBtn.disabled = false;
    question.focus();
  }
}

form.addEventListener('submit', (e) => {
  e.preventDefault();
  const q = question.value.trim();
  if (q && !sendBtn.disabled) askAgent(q);
});

question.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    const q = question.value.trim();
    if (q && !sendBtn.disabled) askAgent(q);
  }
});

question.addEventListener('input', () => {
  question.style.height = 'auto';
  question.style.height = `${Math.min(question.scrollHeight, 140)}px`;
});

// New Chat (clears session history in SQLite & resets view)
document.getElementById('newChatBtn').addEventListener('click', async () => {
  try {
    await fetch('/api/history', {
      method: 'DELETE',
      headers: { 'X-Session-Id': sessionId },
    });
  } catch (_) {}
  chat.innerHTML = '';
  heroSection.classList.remove('is-compact');
  renderTrace([]);
  sourceUsed.textContent = '—';
});

// Clear session indexed docs
document.getElementById('clearDocsBtn').addEventListener('click', async () => {
  try {
    await fetch('/api/documents', {
      method: 'DELETE',
      headers: { 'X-Session-Id': sessionId },
    });
    await refreshDocuments();
  } catch (_) {}
});

// Upload modal
const modal = document.getElementById('uploadModal');
const fileInput = document.getElementById('fileInput');
const fileNameLabel = document.getElementById('fileNameLabel');
const uploadStatus = document.getElementById('uploadStatus');

function openModal() {
  uploadStatus.textContent = '';
  modal.classList.remove('hidden');
}

function closeModal() {
  modal.classList.add('hidden');
}

document.getElementById('openUpload').onclick = openModal;
document.getElementById('guideUploadRow').onclick = openModal;
document.getElementById('closeUpload').onclick = closeModal;
modal.addEventListener('click', (e) => {
  if (e.target === modal) closeModal();
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (!modal.classList.contains('hidden')) closeModal();
    if (traceDrawer.classList.contains('is-open')) closeTrace();
    if (docsDrawer.classList.contains('is-open')) closeDocs();
  }
});

fileInput.addEventListener('change', () => {
  const file = fileInput.files[0];
  fileNameLabel.textContent = file ? file.name : 'Choose .pdf, .txt, .md, or .docx…';
});

document.getElementById('uploadBtn').onclick = async () => {
  const file = fileInput.files[0];
  if (!file) {
    uploadStatus.textContent = 'Choose a file first.';
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    uploadStatus.textContent = 'Error: File exceeds 10 MB limit.';
    return;
  }
  uploadStatus.textContent = 'Indexing document…';
  const fd = new FormData();
  fd.append('file', file);
  try {
    const r = await fetch('/api/ingest', {
      method: 'POST',
      headers: { 'X-Session-Id': sessionId },
      body: fd,
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Upload failed');
    uploadStatus.textContent = `Indexed ${d.file}: ${d.chunks} chunks (raw file removed from disk).`;
    fileInput.value = '';
    fileNameLabel.textContent = 'Choose .pdf, .txt, .md, or .docx…';
    await refreshDocuments();
  } catch (e) {
    uploadStatus.textContent = `Error: ${e.message}`;
  }
};

// Initial load
refreshDocuments();
loadHistory();
