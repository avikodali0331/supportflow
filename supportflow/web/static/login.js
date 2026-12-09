// Sign-in page: the demo account buttons fill in the email (the customer one from the class-account list).
document.querySelectorAll('[data-email], [data-email-from]').forEach(b => b.addEventListener('click', () => {
  document.getElementById('email').value = b.dataset.email || document.getElementById(b.dataset.emailFrom).value;
  document.querySelector('[name=password]').focus();
}));
