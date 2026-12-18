// Theme switch of the static pages (the dashboard uses a Dash callback with the same storage key).
(function () {
  var btn = document.getElementById('theme-toggle');
  if (!btn) return;
  btn.addEventListener('click', function () {
    var root = document.documentElement;
    var t = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', t);
    try { localStorage.setItem('fseval-theme', t); } catch (e) {}
  });
})();
