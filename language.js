// Each translation has a stable URL, even without JavaScript or storage.
(() => {
  const key = 'hazardtwin3d.language';
  const alternate = document.querySelector('link[rel="alternate"]');
  try {
    if (location.pathname.endsWith('/') && localStorage.getItem(key) === 'zh-CN') {
      location.replace(alternate.href + location.search + location.hash);
      return;
    }
    localStorage.setItem(key, document.documentElement.lang);
  } catch { /* Explicit links also work in storage-restricted browsers. */ }

  document.addEventListener('DOMContentLoaded', () => {
    const toggle = document.querySelector('.language-switch');
    const syncTarget = () => {
      toggle.hash = location.hash;
      toggle.search = location.search;
    };
    syncTarget();
    window.addEventListener('hashchange', syncTarget);
    toggle.addEventListener('click', () => {
      const current = document.querySelector('.guide-layout [aria-current="location"]');
      if (!location.hash && current) toggle.hash = current.hash;
    });
  });
})();
