// Request form: show only the fields and policies for the chosen request type; hidden fields are
// disabled so they aren't sent.
(() => {
  const form = document.getElementById('request-form');
  const sync = () => {
    const picked = (form.querySelector('[name=intent]:checked') || {}).value;
    document.querySelectorAll('[data-intents]').forEach(el => {
      const show = picked && el.dataset.intents.split(' ').includes(picked);
      el.hidden = !show;
      el.querySelectorAll('input').forEach(i => { i.disabled = !show; });
    });
    const remedies = [...form.querySelectorAll('[name=remedy]')].filter(i => !i.disabled);
    if (remedies.length && !remedies.some(i => i.checked)) remedies[0].checked = true;
  };
  form.addEventListener('change', e => { if (e.target.name === 'intent') sync(); });
  sync();
})();
