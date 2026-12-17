/**
 * AI Text Detector — Shared Theme & Navigation Controller
 * Loaded synchronously in <head> across all 4 HTML pages to prevent theme flash.
 * Zero external dependencies, 100% client-side localStorage persistence.
 */
(function initThemeAndNavigation() {
  const STORAGE_KEY = 'ai_text_detector_theme';
  const DEFAULT_THEME = 'dark';

  function getSavedTheme() {
    try {
      const stored = window.localStorage.getItem(STORAGE_KEY);
      if (stored === 'light' || stored === 'dark') {
        return stored;
      }
    } catch (_err) {
      // Ignore storage access restrictions in private browsing modes.
    }
    return DEFAULT_THEME;
  }

  function applyTheme(theme, persist) {
    const normalized = theme === 'light' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', normalized);

    if (persist) {
      try {
        window.localStorage.setItem(STORAGE_KEY, normalized);
      } catch (_err) {
        // Ignore storage write errors.
      }
    }

    updateToggleButtons(normalized);

    try {
      window.dispatchEvent(
        new CustomEvent('themechange', { detail: { theme: normalized } })
      );
    } catch (_err) {
      // Ignore CustomEvent errors in older environments.
    }
  }

  function buildThemeIcon(isDark) {
    if (isDark) {
      // Sun icon indicates clicking switches to Day Mode
      return (
        '<svg class="theme-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
        '<circle cx="12" cy="12" r="4"></circle>' +
        '<path d="M12 2v2"></path><path d="M12 20v2"></path>' +
        '<path d="m4.93 4.93 1.41 1.41"></path><path d="m17.66 17.66 1.41 1.41"></path>' +
        '<path d="M2 12h2"></path><path d="M20 12h2"></path>' +
        '<path d="m6.34 17.66-1.41 1.41"></path><path d="m19.07 4.93-1.41 1.41"></path>' +
        '</svg>'
      );
    }
    // Moon icon indicates clicking switches to Night Mode
    return (
      '<svg class="theme-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
      'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"></path>' +
      '</svg>'
    );
  }

  function updateToggleButtons(theme) {
    const isDark = theme === 'dark';
    const buttons = document.querySelectorAll('[data-theme-toggle]');
    buttons.forEach(function (btn) {
      btn.setAttribute('aria-pressed', isDark ? 'false' : 'true');
      btn.setAttribute(
        'aria-label',
        isDark ? 'Switch to Day Mode' : 'Switch to Night Mode'
      );
      btn.innerHTML =
        buildThemeIcon(isDark) +
        '<span>' +
        (isDark ? 'Day Mode' : 'Night Mode') +
        '</span>';
    });
  }

  function highlightActiveNavigation() {
    const pathname = window.location.pathname || '/';
    let currentFile = pathname.split('/').pop() || 'index.html';
    if (currentFile === '' || currentFile === '/') {
      currentFile = 'index.html';
    }

    const navLinks = document.querySelectorAll('[data-nav-page]');
    navLinks.forEach(function (link) {
      const target = link.getAttribute('data-nav-page');
      const isActive = target === currentFile;
      link.classList.toggle('is-active', isActive);
      if (isActive) {
        link.setAttribute('aria-current', 'page');
      } else {
        link.removeAttribute('aria-current');
      }
    });
  }

  function initMobileMenu() {
    const menuBtn = document.getElementById('mobile-menu-toggle');
    const drawer = document.getElementById('mobile-nav-drawer');
    if (!menuBtn || !drawer) {
      return;
    }

    menuBtn.addEventListener('click', function () {
      const expanded = menuBtn.getAttribute('aria-expanded') === 'true';
      menuBtn.setAttribute('aria-expanded', expanded ? 'false' : 'true');
      drawer.classList.toggle('is-open', !expanded);
    });
  }

  function initToTopButton() {
    if (document.getElementById('to-top-btn')) {
      return;
    }

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.id = 'to-top-btn';
    btn.className = 'to-top-btn';
    btn.setAttribute('aria-label', 'Back to top');
    btn.setAttribute('title', 'Back to top');
    btn.innerHTML =
      '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
      'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<path d="M12 19V5"></path>' +
      '<path d="m5 12 7-7 7 7"></path>' +
      '</svg>';

    document.body.appendChild(btn);

    function syncVisibility() {
      const y = window.scrollY || window.pageYOffset || 0;
      btn.classList.toggle('is-visible', y > 260);
    }

    btn.addEventListener('click', function () {
      const reduced =
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      window.scrollTo({
        top: 0,
        behavior: reduced ? 'auto' : 'smooth',
      });
    });

    window.addEventListener('scroll', syncVisibility, { passive: true });
    syncVisibility();
  }

  function initFeatureFlipCards() {
    const cards = document.querySelectorAll('.feature-card');
    if (!cards.length) {
      return;
    }

    let lastPointerType = '';
    cards.forEach(function (card) {
      card.addEventListener('pointerdown', function (e) {
        lastPointerType = e.pointerType || '';
      });

      card.addEventListener('click', function () {
        const isTouchLike =
          lastPointerType !== 'mouse' ||
          (typeof window.matchMedia === 'function' &&
            window.matchMedia('(hover: none)').matches);
        if (!isTouchLike) {
          return;
        }
        const willFlip = !card.classList.contains('is-flipped');
        cards.forEach(function (other) {
          if (other !== card) {
            other.classList.remove('is-flipped');
          }
        });
        card.classList.toggle('is-flipped', willFlip);
      });
    });

    document.addEventListener('click', function (e) {
      if (!e.target || !e.target.closest || !e.target.closest('.feature-card')) {
        cards.forEach(function (card) {
          card.classList.remove('is-flipped');
        });
      }
    });
  }

  // Immediately apply saved theme before first paint (prevents FOUC)
  const initialTheme = getSavedTheme();
  document.documentElement.setAttribute('data-theme', initialTheme);

  document.addEventListener('DOMContentLoaded', function () {
    const currentTheme =
      document.documentElement.getAttribute('data-theme') || DEFAULT_THEME;
    updateToggleButtons(currentTheme);
    highlightActiveNavigation();
    initMobileMenu();
    initToTopButton();
    initFeatureFlipCards();

    const buttons = document.querySelectorAll('[data-theme-toggle]');
    buttons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        const active =
          document.documentElement.getAttribute('data-theme') || DEFAULT_THEME;
        applyTheme(active === 'dark' ? 'light' : 'dark', true);
      });
    });
  });

  // Expose helper for programmatic checks
  window.__AI_TEXT_DETECTOR_THEME__ = {
    getTheme: function () {
      return document.documentElement.getAttribute('data-theme') || DEFAULT_THEME;
    },
    setTheme: function (theme) {
      applyTheme(theme, true);
    },
  };
})();
