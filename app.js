'use strict';
const zh = document.documentElement.lang === 'zh-CN';
const toast = document.querySelector('#toast');
let toastTimer;
function notify(message) {
  clearTimeout(toastTimer);
  toast.textContent = message;
  toast.classList.add('visible');
  toastTimer = setTimeout(() => toast.classList.remove('visible'), 2400);
}
// Use the same clipboard controls for tutorial examples and homepage snippets.
document.querySelectorAll('#guide pre').forEach((block, index) => {
  block.id = 'guide-code-' + index;
  const box = document.createElement('div');
  box.className = 'codebox';
  const bar = document.createElement('div');
  bar.className = 'code-toolbar';
  const copy = document.createElement('button');
  copy.textContent = zh ? '复制' : 'Copy';
  copy.dataset.copy = block.id;
  bar.append(block.dataset.label || 'Bash', copy);
  block.before(box);
  box.append(bar, block);
});

// Preserve links shared when the guide was part of the homepage.
if (document.querySelector('#overview') && /^#(guide|modules|install|single|batch|reconstruct|evaluate|demo|gui|reports)$/.test(location.hash)) {
  location.replace((zh ? 'tutorial.zh.html' : 'tutorial.html') + location.hash);
}
for (const link of document.querySelectorAll('a[download]')) {
  link.addEventListener('click', () => notify(zh ? '已请求下载 ' + link.pathname.split('/').pop() + '，请查看浏览器下载列表' : 'Check your downloads for ' + link.pathname.split('/').pop()));
}

for (const button of document.querySelectorAll('[data-copy]')) {
  button.addEventListener('click', async () => {
    const text = document.getElementById(button.dataset.copy).textContent;
    try {
      if (navigator.clipboard && window.isSecureContext) await navigator.clipboard.writeText(text);
      else {
        const field = document.createElement('textarea');
        field.value = text;
        field.style.cssText = 'position:fixed;left:-9999px';
        document.body.append(field); field.select();
        const ok = document.execCommand('copy'); field.remove(); button.focus();
        if (!ok) throw new Error('Clipboard unavailable');
      }
      notify(zh ? '已复制到剪贴板' : 'Copied to clipboard');
    } catch { notify(zh ? '无法自动复制，请选中代码后复制' : 'Select the code and copy it manually.'); }
  });
}
if (document.getElementById('guide')) {
  const links = [...document.querySelectorAll('.guide-layout nav a')];
  const chapters = links.map(link => document.querySelector(link.hash));
  function updateChapter() {
    const active = chapters.filter(chapter => chapter.getBoundingClientRect().top <= 115).length - 1;
    links.forEach((link, i) => {
      if (i === active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }
  window.addEventListener('scroll', updateChapter, {passive:true});
  updateChapter();
} else {
  setupHome();
}

function setupHome() {
const tabs = [...document.querySelectorAll('[data-tab]')];
function selectTab(button) {
  for (const tab of tabs) {
    const selected = tab === button;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
    document.getElementById(tab.getAttribute('aria-controls')).hidden = !selected;
  }
}
for (const button of tabs) {
  button.addEventListener('click', () => selectTab(button));
  button.addEventListener('keydown', event => {
    let index = tabs.indexOf(button);
    if (event.key === 'ArrowRight') index = (index + 1) % tabs.length;
    else if (event.key === 'ArrowLeft') index = (index + tabs.length - 1) % tabs.length;
    else if (event.key === 'Home') index = 0;
    else if (event.key === 'End') index = tabs.length - 1;
    else return;
    event.preventDefault(); selectTab(tabs[index]); tabs[index].focus();
  });
}
const sceneSelect = document.querySelector('#demo-scene');
const video = document.querySelector('#demo-video');
const message = document.querySelector('#video-message');
const sceneNames = {water:'Sink overflow', fire:'Stove fire', electrical:'Appliance falling into water', falling:'Falling object'};
for (const [key, scene] of Object.entries(window.HAZARD_MEDIA)) {
  sceneSelect.add(new Option(zh ? scene.title : sceneNames[key], key));
}
let view = 'third';
const viewNames = zh ? {third:'第三视角',first:'第一视角',dual:'同步双视角'} : {third:'Third person',first:'First person',dual:'Both views'};
function updateVideo() {
  const key = sceneSelect.value;
  const base = `assets/demos/${key}-${view}`;
  video.pause();
  video.poster = base + '.webp';
  video.src = base + '.webm';
  video.setAttribute('aria-label', `${sceneSelect.selectedOptions[0].text} · ${viewNames[view]}${zh ? '预录演示' : ' recorded demo'}`);
  message.textContent = '';
}
updateVideo();
sceneSelect.addEventListener('change', updateVideo);
for (const button of document.querySelectorAll('[data-view]')) {
  button.addEventListener('click', () => {
    view = button.dataset.view;
    for (const item of document.querySelectorAll('[data-view]')) {
      item.classList.toggle('active', item === button);
      item.setAttribute('aria-pressed', String(item === button));
    }
    updateVideo();
  });
}
video.addEventListener('error', () => {
  if (!video.getAttribute('src')) return;
  message.textContent = zh ? '视频暂时无法加载，请检查素材地址或稍后重试。' : 'Unable to load the video. Check the file URL or try again later.';
});

// Publication links are configured separately from presentation and video assets.
for (const link of document.querySelectorAll('[data-publication]')) {
  const url = window.HAZARD_SITE?.links?.[link.dataset.publication];
  if (url) {
    link.href = url;
    link.target = '_blank';
    link.rel = 'noopener';
    link.removeAttribute('aria-disabled');
    link.removeAttribute('title');
    link.querySelector('small')?.remove();
  } else {
    link.addEventListener('click', event => {
      event.preventDefault();
      notify(zh ? 'Coming soon · 链接待补充' : 'Coming soon');
    });
    link.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        notify(zh ? 'Coming soon · 链接待补充' : 'Coming soon');
      }
    });
  }
}

// Fit the scene collage below the actual wrapped header, independent of scroll.
const collage = document.querySelector('.hero-visual');
const caption = collage.querySelector('.visual-caption');
const side = collage.querySelector('.visual-side');
function fitCollage() {
  if (window.matchMedia("(max-width: 580px)").matches) return;
  const top = collage.getBoundingClientRect().top + window.scrollY;
  const available = document.documentElement.clientHeight - top - caption.offsetHeight - 16;
  // The side column holds two 16:9 frames. Measure its share of the grid.
  const ratio = collage.clientWidth / side.clientWidth;
  if (Number.isFinite(ratio)) {
    collage.style.setProperty('--fit-width', Math.max(0, Math.floor(available * ratio * 8 / 9)) + 'px');
  }
}
window.addEventListener('resize', fitCollage);
if ('ResizeObserver' in window) {
  const observer = new ResizeObserver(fitCollage);
  for (const element of collage.parentElement.children) {
    if (element === collage) break;
    observer.observe(element);
  }
  let captionHeight = caption.offsetHeight;
  new ResizeObserver(() => {
    if (captionHeight === caption.offsetHeight) return;
    captionHeight = caption.offsetHeight;
    fitCollage();
  }).observe(caption);
}
fitCollage();
}
