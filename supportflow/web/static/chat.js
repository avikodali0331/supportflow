// Chat page: send a message, show the reply, ticket and proposal cards, and the tool activity.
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

  const post = async (url, body) => {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'application/json', 'X-CSRF-Token': csrf },
      body: JSON.stringify(body),
    });
    return [res, await res.json()];
  };

  const addTool = (call) => {
    step += 1;
    if (activity.firstChild && activity.firstChild.tagName === 'P') activity.firstChild.remove();
    const box = el('div', 'tool');
    const head = el('div', 'row between');
    head.append(el('strong', 'mono', call.name), el('span', 'small muted', 'step ' + step));
    const args = el('pre', '', 'args: ' + JSON.stringify(call.args));
    const result = el('pre', '', 'result: ' + JSON.stringify(call.result, null, 1));
    box.append(head, args, result);
    activity.prepend(box);
  };

  const ticketCard = (c) => {
    const a = el('a', 'ticket-link ticket-card');
    a.href = '/tickets/' + c.ticket_id;
    const top = el('span', 'row between');
    top.append(el('strong', '', 'Ticket T-' + c.ticket_id), el('span', 'badge ' + c.css, c.label));
    a.append(top, el('span', 'small muted', 'Open the ticket for details and photos'));
    return a;
  };

  // The same card chat.html renders for stored messages.
  const proposalCard = (p) => {
    const box = el('div', 'proposal');
    box.dataset.message = p.message_id;
    const list = el('ul', 'small soft');
    p.details.forEach(d => list.append(el('li', '', d)));
    box.append(el('strong', '', p.title), list);
    if (p.ticket) { box.append(ticketCard(p.ticket)); return box; }
    if (p.attest) {
      [['item_unused', 'The item is unused.'], ['original_packaging', "It's in its original packaging."]].forEach(([name, text]) => {
        const label = el('label', 'check small');
        const tick = el('input');
        tick.type = 'checkbox';
        tick.dataset.attest = name;
        label.append(tick, ' ', el('span', '', text));
        box.append(label);
      });
    }
    const button = el('button', 'btn small', p.button);
    button.type = 'button';
    button.dataset.confirm = '';
    box.append(button);
    return box;
  };

  const addMessage = (who, text, cards, proposal) => {
    const m = el('div', 'msg ' + who, text);
    (cards || []).forEach(c => m.append(ticketCard(c)));
    if (proposal) m.append(proposalCard(proposal));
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
      const [res, data] = await post('/chat/messages', { message: text });
      typing.remove();
      if (!res.ok) { addMessage('assistant', data.error || 'Something went wrong. Please try again.'); return; }
      (data.tool_calls || []).forEach(addTool);
      addMessage('assistant', data.text, [], data.proposal);
    } catch (err) {
      typing.remove();
      addMessage('assistant', 'The connection dropped. Please try again.');
    } finally {
      send.disabled = false;
      input.focus();
    }
  });

  // A proposal is sent only when the customer presses its button.
  log.addEventListener('click', async (e) => {
    const button = e.target.closest('[data-confirm]');
    if (!button) return;
    const card = button.closest('.proposal');
    const body = { message_id: Number(card.dataset.message) };
    card.querySelectorAll('[data-attest]').forEach(tick => { body[tick.dataset.attest] = tick.checked; });
    button.disabled = true;
    try {
      const [res, data] = await post('/chat/confirm', body);
      if (!res.ok) { button.disabled = false; addMessage('assistant', data.error || 'Something went wrong. Please try again.'); return; }
      card.querySelectorAll('label.check, [data-confirm]').forEach(n => n.remove());
      (data.cards || []).forEach(c => card.append(ticketCard(c)));
      (data.tool_calls || []).forEach(addTool);
      addMessage('assistant', data.text);
    } catch (err) {
      button.disabled = false;
      addMessage('assistant', 'The connection dropped. Please try again.');
    }
  });
})();
