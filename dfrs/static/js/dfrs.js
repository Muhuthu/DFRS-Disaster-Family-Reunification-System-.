/* DFRS front-end helpers: navigation drawers, toasts, PWA install. */
(function () {
    "use strict";

    // ------------------------------------------------------------
    // Storage helpers (localStorage can be blocked: never throw)
    // ------------------------------------------------------------
    function store(key, value) {
        try { localStorage.setItem(key, value); } catch (e) { /* ignore */ }
    }
    function read(key) {
        try { return localStorage.getItem(key); } catch (e) { return null; }
    }

    // ------------------------------------------------------------
    // Sidebar drawer (agent / admin) and public menu
    // ------------------------------------------------------------
    const body = document.body;

    function openSidebar() { body.classList.add("sidebar-open"); }
    function closeSidebar() { body.classList.remove("sidebar-open"); }

    document.addEventListener("click", function (e) {
        const opener = e.target.closest("[data-open='sidebar']");
        if (opener) { openSidebar(); return; }

        const closer = e.target.closest("[data-close='sidebar']");
        if (closer) { closeSidebar(); return; }

        const pubToggle = e.target.closest("[data-toggle='pub-nav']");
        if (pubToggle) {
            const open = body.classList.toggle("pub-nav-open");
            pubToggle.setAttribute("aria-expanded", open ? "true" : "false");
        }
    });

    document.addEventListener("keydown", function (e) {
        if (e.key === "Escape") {
            closeSidebar();
            body.classList.remove("pub-nav-open");
            hideSheet(false);
        }
    });

    // ------------------------------------------------------------
    // Toasts: success messages fade out after 6 s
    // ------------------------------------------------------------
    setTimeout(function () {
        document.querySelectorAll(".flash-toasts .flash.success").forEach(function (el) {
            el.classList.add("leaving");
            setTimeout(function () { el.remove(); }, 400);
        });
    }, 6000);

    // ------------------------------------------------------------
    // Wide tables: wrap in a horizontal scroller on small screens
    // ------------------------------------------------------------
    document.querySelectorAll(".page table").forEach(function (table) {
        const parent = table.parentElement;
        if (parent && (parent.classList.contains("table-scroll") ||
                       parent.classList.contains("table-wrap") ||
                       parent.classList.contains("users-table-container"))) {
            return;
        }
        const wrap = document.createElement("div");
        wrap.className = "table-scroll";
        parent.insertBefore(wrap, table);
        wrap.appendChild(table);
    });

    // ------------------------------------------------------------
    // PWA install
    // ------------------------------------------------------------
    const DISMISS_KEY = "dfrs-pwa-dismissed-at";
    const INSTALLED_KEY = "dfrs-pwa-installed";
    const SNOOZE_DAYS = 3;

    let deferredPrompt = null;
    const sheet = document.getElementById("pwa-sheet");
    const triggers = document.querySelectorAll(".pwa-install-trigger");

    function isStandalone() {
        return window.matchMedia("(display-mode: standalone)").matches ||
               window.matchMedia("(display-mode: minimal-ui)").matches ||
               window.navigator.standalone === true;
    }

    function platform() {
        const ua = navigator.userAgent || "";
        const iOS = /iphone|ipad|ipod/i.test(ua) ||
                    (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
        if (iOS) return "ios";
        if (/android/i.test(ua)) return "android";
        return "desktop";
    }

    function setMode(mode) {
        if (!sheet) return;
        sheet.querySelectorAll("[data-pwa-mode]").forEach(function (el) {
            el.hidden = el.getAttribute("data-pwa-mode") !== mode;
        });
    }

    function currentMode() {
        return deferredPrompt ? "prompt" : platform();
    }

    function showSheet() {
        if (!sheet || isStandalone()) return;
        setMode(currentMode());
        sheet.hidden = false;
        requestAnimationFrame(function () { sheet.classList.add("open"); });
        const first = sheet.querySelector("#pwa-install-btn:not([hidden]), .btn");
        if (first) first.focus({ preventScroll: true });
    }

    function hideSheet(snooze) {
        if (!sheet || sheet.hidden) return;
        sheet.classList.remove("open");
        setTimeout(function () { sheet.hidden = true; }, 250);
        if (snooze) store(DISMISS_KEY, String(Date.now()));
    }

    function recentlyDismissed() {
        const at = parseInt(read(DISMISS_KEY) || "0", 10);
        return at && (Date.now() - at) < SNOOZE_DAYS * 86400000;
    }

    window.addEventListener("beforeinstallprompt", function (e) {
        e.preventDefault();          // we show our own popup instead
        deferredPrompt = e;
        if (sheet && !sheet.hidden) setMode("prompt");
    });

    window.addEventListener("appinstalled", function () {
        store(INSTALLED_KEY, "1");
        deferredPrompt = null;
        hideSheet(false);
        triggers.forEach(function (t) { t.hidden = true; });
    });

    if (sheet) {
        // "Install app" button in the header stays available on every
        // family page unless the app is already open as an installed app.
        if (!isStandalone()) {
            triggers.forEach(function (t) {
                t.hidden = false;
                t.addEventListener("click", showSheet);
            });
        }

        sheet.querySelectorAll("[data-pwa-dismiss]").forEach(function (el) {
            el.addEventListener("click", function () { hideSheet(true); });
        });

        const installBtn = document.getElementById("pwa-install-btn");
        if (installBtn) {
            installBtn.addEventListener("click", async function () {
                if (!deferredPrompt) { setMode(platform()); return; }
                deferredPrompt.prompt();
                const choice = await deferredPrompt.userChoice;
                deferredPrompt = null;
                if (choice && choice.outcome === "accepted") {
                    store(INSTALLED_KEY, "1");
                    hideSheet(false);
                } else {
                    hideSheet(true);
                }
            });
        }

        // Show automatically a moment after the page loads.
        if (!isStandalone() && !recentlyDismissed() && read(INSTALLED_KEY) !== "1") {
            setTimeout(showSheet, 2500);
        }
    }
})();
