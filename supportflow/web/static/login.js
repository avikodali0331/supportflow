// Sign-in page: the demo account buttons fill in the email.
document.querySelectorAll('[data-email]').forEach(b => b.addEventListener('click', () => {
  document.getElementById('email').value = b.dataset.email;
  document.querySelector('[name=password]').focus();
}));
