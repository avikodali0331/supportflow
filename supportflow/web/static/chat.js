// Chat page: send a message, show the reply, ticket cards and the tool activity.
(() => {
  const log = document.getElementById('log');
  const form = document.getElementById('chat-form');
  const input = document.getElementById('message');
  const send = document.getElementById('send');
  const activity = document.getElementById('activity');
  const csrf = document.querySelector('meta[name=csrf-token]').content;
  let step = 0;

  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const scroll = () => { log.scrollTop = log.scrollHeight; };

  const addTool = (call) => {
    step += 1;
    const box = el('div', 'tool');
    const head = el('div', 'row between');
    head.append(el('strong', 'mono', call.name), el('span', 'small muted', 'step ' + step));
    const args = el('pre', '', 'args: ' + JSON.stringify(call.args));
    const result = el('pre', '', 'result: ' + JSON.stringify(call.result, null, 1));
    box.append(head, args, result);
    activity.prepend(box);
  };

  const addMessage = (who, text, cards) => {
    const m = el('div', 'msg ' + who, text);
    (cards || []).forEach(c => {
      const a = el('a', 'ticket-link ticket-card');
      a.href = '/tickets/' + c.ticket_id;
      const top = el('span', 'row between');
      top.append(el('strong', '', 'Ticket T-' + c.ticket_id), el('span', 'badge ' + c.css, c.label));
      a.append(top, el('span', 'small muted', 'Open the ticket for details and photos'));
      m.append(a);
    });
    log.append(m);
    scroll();
  };

  try { JSON.parse(document.getElementById('activity-data').textContent).forEach(addTool); } catch (e) { /* none */ }
  if (!activity.children.length) activity.append(el('p', 'small muted', 'No tool calls yet.'));
  scroll();

  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    addMessage('customer', text);
    input.value = '';
    send.disabled = true;
    const typing = el('div', 'typing', 'The assistant is working on it...');
    log.append(typing); scroll();
    try {
      const res = await fetch('/chat/messages', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Accept': 'application/json', 'X-CSRF-Token': csrf },
        body: JSON.stringify({ message: text }),
      });
      const data = await res.json();
      typing.remove();
      if (!res.ok) { addMessage('assistant', data.error || 'Something went wrong. Please try again.'); return; }
      if (activity.firstChild && activity.firstChild.tagName === 'P') activity.firstChild.remove();
      (data.tool_calls || []).forEach(addTool);
      addMessage('assistant', data.text, data.cards);
    } catch (err) {
      typing.remove();
      addMessage('assistant', 'The connection dropped. Please try again.');
    } finally {
      send.disabled = false;
      input.focus();
    }
  });
})();
