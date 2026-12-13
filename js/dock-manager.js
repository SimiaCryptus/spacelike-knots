/**
 * DockManager — Zero-dependency floatable, dockable, resizable, rearrangeable panel workspace.
 *
 * Features:
 * - Binary split-tree docked layout with draggable horizontal & vertical splitters
 * - Tabbed panel stacks (drag tabs to reorder, stack, split-dock, or tear off to float)
 * - Floating windows with titlebar drag, 8-way edge/corner resize, collapse, z-index focus, and re-dock
 * - Visual 5-zone magnetic drop preview overlay (left, right, top, bottom, center/tab)
 * - Automatic layout persistence to localStorage + one-click Reset Layout
 * - Reparents existing DOM panel elements so all event listeners and canvas contexts stay intact
 */

const STORAGE_KEY = 'knot-coaster-dock-layout-v2';

let nextStackId = 1;
function genStackId() {
  return `dock-stack-${nextStackId++}`;
}

function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

export class DockManager {
  /**
   * @param {Object} config
   * @param {HTMLElement} config.workspaceEl - Root container for the docked split tree.
   * @param {HTMLElement} config.floatLayerEl - Container for floating panel windows.
   * @param {HTMLElement} [config.toolbarEl] - Optional header toolbar for panel toggles & reset.
   * @param {Array<{id: string, title: string, el: HTMLElement, defaultFloat?: {x:number,y:number,w:number,h:number}}>} config.panels
   * @param {Object} config.defaultLayout - Default split-tree layout object.
   * @param {Function} [config.onLayoutChange] - Callback fired after any layout/resize change.
   */
  constructor({ workspaceEl, floatLayerEl, toolbarEl = null, panels, defaultLayout, onLayoutChange = null }) {
    this.workspaceEl = workspaceEl;
    this.floatLayerEl = floatLayerEl;
    this.toolbarEl = toolbarEl;
    this.onLayoutChange = onLayoutChange;

    this.panelMap = new Map();
    panels.forEach((p) => {
      this.panelMap.set(p.id, {
        id: p.id,
        title: p.title,
        el: p.el,
        defaultFloat: p.defaultFloat || { x: 100, y: 90, w: 420, h: 460 },
      });
    });

    this.defaultLayout = defaultLayout;
    this.zCounter = 200;

    // Drop preview overlay element
    this.dropOverlay = document.createElement('div');
    this.dropOverlay.className = 'dock-drop-overlay hidden';
    document.body.appendChild(this.dropOverlay);

    // Drag state
    this.dragState = null;

    // Load persisted state or default
    this.state = this._loadState() || this._createDefaultState();

    // Global pointer handlers for drag-and-drop
    this._onPointerMove = this._handlePointerMove.bind(this);
    this._onPointerUp = this._handlePointerUp.bind(this);

    this.render();
  }

  _createDefaultState() {
    return {
      tree: deepClone(this.defaultLayout),
      floating: {}, // id -> { x, y, w, h, z, collapsed }
      hidden: [], // string[]
    };
  }

  _loadState() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== 'object') return null;

      // Validate that all known panels appear somewhere (tree, floating, or hidden)
      const known = new Set(this.panelMap.keys());
      const found = new Set();

      const walk = (node) => {
        if (!node) return null;
        if (node.type === 'stack') {
          const valid = (node.panels || []).filter((id) => known.has(id) && !found.has(id));
          valid.forEach((id) => found.add(id));
          if (valid.length === 0) return null;
          return {
            type: 'stack',
            id: node.id || genStackId(),
            panels: valid,
            active: valid.includes(node.active) ? node.active : valid[0],
          };
        }
        if (node.type === 'split') {
          const first = walk(node.first);
          const second = walk(node.second);
          if (!first) return second;
          if (!second) return first;
          return {
            type: 'split',
            direction: node.direction === 'vertical' ? 'vertical' : 'horizontal',
            ratio: Math.max(0.1, Math.min(0.9, Number(node.ratio) || 0.5)),
            first,
            second,
          };
        }
        return null;
      };

      const tree = walk(parsed.tree);
      const floating = {};
      if (parsed.floating && typeof parsed.floating === 'object') {
        for (const [id, geom] of Object.entries(parsed.floating)) {
          if (known.has(id) && !found.has(id)) {
            found.add(id);
            floating[id] = {
              x: Number(geom.x) || 80,
              y: Number(geom.y) || 80,
              w: Math.max(220, Number(geom.w) || 400),
              h: Math.max(160, Number(geom.h) || 420),
              z: Number(geom.z) || ++this.zCounter,
              collapsed: Boolean(geom.collapsed),
            };
          }
        }
      }

      const hidden = [];
      if (Array.isArray(parsed.hidden)) {
        for (const id of parsed.hidden) {
          if (known.has(id) && !found.has(id)) {
            found.add(id);
            hidden.push(id);
          }
        }
      }

      // If any new panel wasn't in saved state, fall back to default layout
      if (found.size !== known.size) return null;

      return { tree, floating, hidden };
    } catch {
      return null;
    }
  }

  _saveState() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(this.state));
    } catch {
      // Ignore storage quota errors
    }
  }

  resetLayout() {
    this.state = this._createDefaultState();
    this._saveState();
    this.render();
  }

  applyLayout(tree, { save = true } = {}) {
    this.state = {
      tree: deepClone(tree),
      floating: {},
      hidden: [],
    };
    if (save) this._saveState();
    this.render();
  }

  // --- Tree manipulation helpers ---

  _removePanelFromTree(node, panelId) {
    if (!node) return null;
    if (node.type === 'stack') {
      const idx = node.panels.indexOf(panelId);
      if (idx === -1) return node;
      const nextPanels = node.panels.filter((id) => id !== panelId);
      if (nextPanels.length === 0) return null;
      return {
        ...node,
        panels: nextPanels,
        active: node.active === panelId ? nextPanels[Math.min(idx, nextPanels.length - 1)] : node.active,
      };
    }
    if (node.type === 'split') {
      const first = this._removePanelFromTree(node.first, panelId);
      const second = this._removePanelFromTree(node.second, panelId);
      if (!first) return second;
      if (!second) return first;
      return { ...node, first, second };
    }
    return node;
  }

  _insertPanelIntoTree(node, targetStackId, panelId, zone) {
    if (!node) {
      return { type: 'stack', id: genStackId(), panels: [panelId], active: panelId };
    }
    if (node.type === 'stack') {
      if (node.id !== targetStackId) return node;
      if (zone === 'center') {
        const panels = node.panels.includes(panelId) ? node.panels : [...node.panels, panelId];
        return { ...node, panels, active: panelId };
      }
      const newLeaf = { type: 'stack', id: genStackId(), panels: [panelId], active: panelId };
      const direction = zone === 'left' || zone === 'right' ? 'horizontal' : 'vertical';
      const isFirst = zone === 'left' || zone === 'top';
      return {
        type: 'split',
        direction,
        ratio: 0.5,
        first: isFirst ? newLeaf : node,
        second: isFirst ? node : newLeaf,
      };
    }
    if (node.type === 'split') {
      return {
        ...node,
        first: this._insertPanelIntoTree(node.first, targetStackId, panelId, zone),
        second: this._insertPanelIntoTree(node.second, targetStackId, panelId, zone),
      };
    }
    return node;
  }

  _findFirstStackId(node) {
    if (!node) return null;
    if (node.type === 'stack') return node.id;
    return this._findFirstStackId(node.first) || this._findFirstStackId(node.second);
  }

  _setStackActive(node, stackId, panelId) {
    if (!node) return;
    if (node.type === 'stack' && node.id === stackId) {
      node.active = panelId;
      return;
    }
    if (node.type === 'split') {
      this._setStackActive(node.first, stackId, panelId);
      this._setStackActive(node.second, stackId, panelId);
    }
  }

  _findPanelStack(node, panelId) {
    if (!node) return null;
    if (node.type === 'stack') {
      return node.panels.includes(panelId) ? node : null;
    }
    if (node.type === 'split') {
      return this._findPanelStack(node.first, panelId) || this._findPanelStack(node.second, panelId);
    }
    return null;
  }

  // --- Public Panel Actions ---

  floatPanel(panelId, x = null, y = null) {
    const meta = this.panelMap.get(panelId);
    if (!meta) return;

    this.state.tree = this._removePanelFromTree(this.state.tree, panelId);
    this.state.hidden = this.state.hidden.filter((id) => id !== panelId);

    const existing = this.state.floating[panelId];
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const w = existing ? existing.w : Math.min(meta.defaultFloat.w, vw - 40);
    const h = existing ? existing.h : Math.min(meta.defaultFloat.h, vh - 90);
    const fx = x !== null ? x : existing ? existing.x : meta.defaultFloat.x;
    const fy = y !== null ? y : existing ? existing.y : meta.defaultFloat.y;

    this.state.floating[panelId] = {
      x: Math.max(8, Math.min(vw - 120, fx)),
      y: Math.max(52, Math.min(vh - 60, fy)),
      w,
      h,
      z: ++this.zCounter,
      collapsed: false,
    };

    this._saveState();
    this.render();
  }

  dockPanel(panelId, targetStackId = null, zone = 'right') {
    if (!this.panelMap.has(panelId)) return;

    // Prevent docking a panel onto itself if it's the only panel in targetStack
    const currentStack = this._findPanelStack(this.state.tree, panelId);
    if (currentStack && currentStack.id === targetStackId && currentStack.panels.length === 1) {
      return;
    }

    delete this.state.floating[panelId];
    this.state.hidden = this.state.hidden.filter((id) => id !== panelId);
    this.state.tree = this._removePanelFromTree(this.state.tree, panelId);

    const stackId = targetStackId || this._findFirstStackId(this.state.tree);
    if (!stackId || !this.state.tree) {
      this.state.tree = { type: 'stack', id: genStackId(), panels: [panelId], active: panelId };
    } else {
      this.state.tree = this._insertPanelIntoTree(this.state.tree, stackId, panelId, zone);
    }

    this._saveState();
    this.render();
  }

  hidePanel(panelId) {
    if (!this.panelMap.has(panelId)) return;
    this.state.tree = this._removePanelFromTree(this.state.tree, panelId);
    delete this.state.floating[panelId];
    if (!this.state.hidden.includes(panelId)) {
      this.state.hidden.push(panelId);
    }
    this._saveState();
    this.render();
  }

  showOrFocusPanel(panelId) {
    if (!this.panelMap.has(panelId)) return;

    if (this.state.hidden.includes(panelId)) {
      this.dockPanel(panelId, null, 'right');
      return;
    }

    if (this.state.floating[panelId]) {
      this.state.floating[panelId].collapsed = false;
      this.state.floating[panelId].z = ++this.zCounter;
      this._saveState();
      this.render();
      return;
    }

    const stack = this._findPanelStack(this.state.tree, panelId);
    if (stack) {
      stack.active = panelId;
      this._saveState();
      this.render();
    }
  }

  // --- Rendering ---

  render() {
    // Detach panel DOM nodes temporarily without destroying them
    for (const { el } of this.panelMap.values()) {
      if (el.parentElement) el.parentElement.removeChild(el);
      el.classList.remove('dock-panel-hidden');
    }

    // 1. Render Docked Split Tree
    this.workspaceEl.innerHTML = '';
    if (this.state.tree) {
      this.workspaceEl.appendChild(this._renderNode(this.state.tree));
    } else {
      const empty = document.createElement('div');
      empty.className = 'dock-empty-workspace';
      empty.innerHTML =
        '<div>All panels are floating or hidden.<br/>Drag a floating window here to dock, or click <strong>Reset Layout</strong>.</div>';
      this.workspaceEl.appendChild(empty);
    }

    // 2. Render Floating Windows
    this.floatLayerEl.innerHTML = '';
    for (const [id, geom] of Object.entries(this.state.floating)) {
      const meta = this.panelMap.get(id);
      if (!meta) continue;
      this.floatLayerEl.appendChild(this._renderFloatingWindow(meta, geom));
    }

    // 3. Render Header Toolbar (panel visibility pills + Reset Layout)
    if (this.toolbarEl) {
      this._renderToolbar();
    }

    // Notify listeners (e.g. canvas resize)
    if (this.onLayoutChange) {
      requestAnimationFrame(() => this.onLayoutChange());
    }
  }

  _renderToolbar() {
    this.toolbarEl.innerHTML = '';
    for (const [id, meta] of this.panelMap.entries()) {
      const isHidden = this.state.hidden.includes(id);
      const isFloating = Boolean(this.state.floating[id]);
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `dock-toolbar-btn ${isHidden ? 'is-hidden' : 'is-visible'} ${isFloating ? 'is-floating' : ''}`;
      btn.title = isHidden ? `Show ${meta.title}` : `Focus ${meta.title}`;
      btn.textContent = meta.title;
      btn.addEventListener('click', () => this.showOrFocusPanel(id));
      this.toolbarEl.appendChild(btn);
    }

    const resetBtn = document.createElement('button');
    resetBtn.type = 'button';
    resetBtn.className = 'dock-toolbar-btn dock-reset-btn';
    resetBtn.title = 'Restore default docked layout';
    resetBtn.textContent = 'Reset Layout';
    resetBtn.addEventListener('click', () => this.resetLayout());
    this.toolbarEl.appendChild(resetBtn);
  }

  _renderNode(node) {
    if (node.type === 'split') {
      const container = document.createElement('div');
      container.className = `dock-split dock-split-${node.direction}`;

      const firstWrap = document.createElement('div');
      firstWrap.className = 'dock-split-pane';
      firstWrap.style.flex = `${node.ratio} 1 0%`;
      firstWrap.appendChild(this._renderNode(node.first));

      const sash = document.createElement('div');
      sash.className = `dock-sash dock-sash-${node.direction}`;
      sash.title = 'Drag to resize';

      const secondWrap = document.createElement('div');
      secondWrap.className = 'dock-split-pane';
      secondWrap.style.flex = `${1 - node.ratio} 1 0%`;
      secondWrap.appendChild(this._renderNode(node.second));

      // Splitter drag logic
      sash.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        sash.classList.add('is-dragging');
        const rect = container.getBoundingClientRect();
        const isHoriz = node.direction === 'horizontal';

        const onMove = (ev) => {
          const total = isHoriz ? rect.width : rect.height;
          if (total <= 0) return;
          const pos = isHoriz ? ev.clientX - rect.left : ev.clientY - rect.top;
          const ratio = Math.max(0.12, Math.min(0.88, pos / total));
          node.ratio = ratio;
          firstWrap.style.flex = `${ratio} 1 0%`;
          secondWrap.style.flex = `${1 - ratio} 1 0%`;
          if (this.onLayoutChange) this.onLayoutChange();
        };

        const onUp = () => {
          sash.classList.remove('is-dragging');
          window.removeEventListener('pointermove', onMove);
          window.removeEventListener('pointerup', onUp);
          this._saveState();
          if (this.onLayoutChange) this.onLayoutChange();
        };

        window.addEventListener('pointermove', onMove);
        window.addEventListener('pointerup', onUp);
      });

      container.appendChild(firstWrap);
      container.appendChild(sash);
      container.appendChild(secondWrap);
      return container;
    }

    // Stack (tabbed leaf)
    const stackEl = document.createElement('div');
    stackEl.className = 'dock-stack';
    stackEl.dataset.stackId = node.id;

    const tabBar = document.createElement('div');
    tabBar.className = 'dock-tabbar';

    const tabsWrap = document.createElement('div');
    tabsWrap.className = 'dock-tabs';

    node.panels.forEach((panelId) => {
      const meta = this.panelMap.get(panelId);
      if (!meta) return;

      const tab = document.createElement('div');
      tab.className = `dock-tab ${node.active === panelId ? 'is-active' : ''}`;
      tab.title = `Drag to rearrange, dock, or float "${meta.title}"`;

      const label = document.createElement('span');
      label.className = 'dock-tab-label';
      label.textContent = meta.title;
      tab.appendChild(label);

      tab.addEventListener('pointerdown', (e) => {
        if (e.button !== 0) return;
        if (e.target.closest('button')) return;
        e.preventDefault();
        if (node.active !== panelId) {
          this._setStackActive(this.state.tree, node.id, panelId);
          this._saveState();
          this.render();
        }
        this._beginDrag(panelId, 'docked', e, node.id);
      });

      tabsWrap.appendChild(tab);
    });

    const actions = document.createElement('div');
    actions.className = 'dock-header-actions';

    const floatBtn = document.createElement('button');
    floatBtn.type = 'button';
    floatBtn.className = 'dock-icon-btn';
    floatBtn.title = 'Float panel';
    floatBtn.innerHTML = '&#x29C9;'; // ⧉
    floatBtn.addEventListener('click', () => this.floatPanel(node.active));

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'dock-icon-btn';
    closeBtn.title = 'Hide panel';
    closeBtn.innerHTML = '&times;';
    closeBtn.addEventListener('click', () => this.hidePanel(node.active));

    actions.appendChild(floatBtn);
    actions.appendChild(closeBtn);

    tabBar.appendChild(tabsWrap);
    tabBar.appendChild(actions);

    const body = document.createElement('div');
    body.className = 'dock-stack-body';

    const activeMeta = this.panelMap.get(node.active) || this.panelMap.get(node.panels[0]);
    if (activeMeta) {
      body.appendChild(activeMeta.el);
    }

    stackEl.appendChild(tabBar);
    stackEl.appendChild(body);
    return stackEl;
  }

  _renderFloatingWindow(meta, geom) {
    const win = document.createElement('div');
    win.className = `dock-float-window ${geom.collapsed ? 'is-collapsed' : ''}`;
    win.dataset.panelId = meta.id;
    win.style.left = `${geom.x}px`;
    win.style.top = `${geom.y}px`;
    win.style.width = `${geom.w}px`;
    win.style.height = geom.collapsed ? 'auto' : `${geom.h}px`;
    win.style.zIndex = String(geom.z);

    const bringToFront = () => {
      geom.z = ++this.zCounter;
      win.style.zIndex = String(geom.z);
    };
    win.addEventListener('pointerdown', bringToFront);

    // Titlebar
    const header = document.createElement('div');
    header.className = 'dock-float-header';

    const title = document.createElement('span');
    title.className = 'dock-float-title';
    title.textContent = meta.title;

    const actions = document.createElement('div');
    actions.className = 'dock-header-actions';

    const dockBtn = document.createElement('button');
    dockBtn.type = 'button';
    dockBtn.className = 'dock-icon-btn';
    dockBtn.title = 'Dock panel back into workspace';
    dockBtn.innerHTML = '&#x229E;'; // ⊞
    dockBtn.addEventListener('click', () => this.dockPanel(meta.id));

    const collapseBtn = document.createElement('button');
    collapseBtn.type = 'button';
    collapseBtn.className = 'dock-icon-btn';
    collapseBtn.title = geom.collapsed ? 'Expand' : 'Collapse';
    collapseBtn.innerHTML = geom.collapsed ? '&#x25A1;' : '&minus;';
    collapseBtn.addEventListener('click', () => {
      geom.collapsed = !geom.collapsed;
      this._saveState();
      this.render();
    });

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'dock-icon-btn';
    closeBtn.title = 'Hide panel';
    closeBtn.innerHTML = '&times;';
    closeBtn.addEventListener('click', () => this.hidePanel(meta.id));

    actions.appendChild(dockBtn);
    actions.appendChild(collapseBtn);
    actions.appendChild(closeBtn);

    header.appendChild(title);
    header.appendChild(actions);

    header.addEventListener('dblclick', (e) => {
      if (e.target.closest('button')) return;
      this.dockPanel(meta.id);
    });

    header.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || e.target.closest('button')) return;
      e.preventDefault();
      bringToFront();
      this._beginDrag(meta.id, 'floating', e, null, win, geom);
    });

    const body = document.createElement('div');
    body.className = 'dock-float-body';
    if (!geom.collapsed) {
      body.appendChild(meta.el);
    }

    win.appendChild(header);
    win.appendChild(body);

    // 8-way resize handles when expanded
    if (!geom.collapsed) {
      const dirs = ['n', 's', 'e', 'w', 'ne', 'nw', 'se', 'sw'];
      dirs.forEach((dir) => {
        const handle = document.createElement('div');
        handle.className = `dock-resize-handle dock-resize-${dir}`;
        handle.addEventListener('pointerdown', (e) => {
          e.preventDefault();
          e.stopPropagation();
          bringToFront();

          const startX = e.clientX;
          const startY = e.clientY;
          const startGeom = { ...geom };
          const MIN_W = 240;
          const MIN_H = 180;

          const onMove = (ev) => {
            const dx = ev.clientX - startX;
            const dy = ev.clientY - startY;

            let nx = startGeom.x;
            let ny = startGeom.y;
            let nw = startGeom.w;
            let nh = startGeom.h;

            if (dir.includes('e')) nw = Math.max(MIN_W, startGeom.w + dx);
            if (dir.includes('s')) nh = Math.max(MIN_H, startGeom.h + dy);
            if (dir.includes('w')) {
              const clampedDx = Math.min(dx, startGeom.w - MIN_W);
              nx = startGeom.x + clampedDx;
              nw = startGeom.w - clampedDx;
            }
            if (dir.includes('n')) {
              const clampedDy = Math.min(dy, startGeom.h - MIN_H);
              ny = Math.max(52, startGeom.y + clampedDy);
              nh = startGeom.h - (ny - startGeom.y);
            }

            geom.x = nx;
            geom.y = ny;
            geom.w = nw;
            geom.h = nh;
            win.style.left = `${nx}px`;
            win.style.top = `${ny}px`;
            win.style.width = `${nw}px`;
            win.style.height = `${nh}px`;

            if (this.onLayoutChange) this.onLayoutChange();
          };

          const onUp = () => {
            window.removeEventListener('pointermove', onMove);
            window.removeEventListener('pointerup', onUp);
            this._saveState();
            if (this.onLayoutChange) this.onLayoutChange();
          };

          window.addEventListener('pointermove', onMove);
          window.addEventListener('pointerup', onUp);
        });
        win.appendChild(handle);
      });
    }

    return win;
  }

  // --- Unified Drag & Magnetic Docking ---

  _beginDrag(panelId, mode, e, sourceStackId = null, floatWin = null, floatGeom = null) {
    this.dragState = {
      panelId,
      mode,
      sourceStackId,
      floatWin,
      floatGeom,
      startX: e.clientX,
      startY: e.clientY,
      origX: floatGeom ? floatGeom.x : 0,
      origY: floatGeom ? floatGeom.y : 0,
      active: false,
      dropTarget: null,
    };
    window.addEventListener('pointermove', this._onPointerMove);
    window.addEventListener('pointerup', this._onPointerUp);
  }

  _computeDropTarget(clientX, clientY, sourcePanelId) {
    const stacks = this.workspaceEl.querySelectorAll('.dock-stack');
    for (const stackEl of stacks) {
      const rect = stackEl.getBoundingClientRect();
      if (
        clientX >= rect.left &&
        clientX <= rect.right &&
        clientY >= rect.top &&
        clientY <= rect.bottom
      ) {
        const stackId = stackEl.dataset.stackId;
        const relX = (clientX - rect.left) / rect.width;
        const relY = (clientY - rect.top) / rect.height;

        // Outer 25% edges split; inner 50% stacks as a tab
        let zone = 'center';
        const dLeft = relX;
        const dRight = 1 - relX;
        const dTop = relY;
        const dBottom = 1 - relY;
        const minEdge = Math.min(dLeft, dRight, dTop, dBottom);

        if (minEdge < 0.25) {
          if (minEdge === dLeft) zone = 'left';
          else if (minEdge === dRight) zone = 'right';
          else if (minEdge === dTop) zone = 'top';
          else zone = 'bottom';
        }

        // Skip no-op drop on a single-panel stack containing only the dragged panel
        const st = this._findPanelStack(this.state.tree, sourcePanelId);
        if (st && st.id === stackId && st.panels.length === 1) {
          return null;
        }

        // Compute visual preview rect
        let preview = { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
        if (zone === 'left') preview.width = rect.width * 0.5;
        else if (zone === 'right') {
          preview.left = rect.left + rect.width * 0.5;
          preview.width = rect.width * 0.5;
        } else if (zone === 'top') preview.height = rect.height * 0.5;
        else if (zone === 'bottom') {
          preview.top = rect.top + rect.height * 0.5;
          preview.height = rect.height * 0.5;
        }

        return { stackId, zone, preview };
      }
    }

    // Check empty workspace container (when all panels were floating)
    if (!this.state.tree) {
      const rect = this.workspaceEl.getBoundingClientRect();
      if (
        clientX >= rect.left &&
        clientX <= rect.right &&
        clientY >= rect.top &&
        clientY <= rect.bottom
      ) {
        return {
          stackId: null,
          zone: 'center',
          preview: { left: rect.left, top: rect.top, width: rect.width, height: rect.height },
        };
      }
    }

    return null;
  }

  _handlePointerMove(e) {
    const ds = this.dragState;
    if (!ds) return;

    const dx = e.clientX - ds.startX;
    const dy = e.clientY - ds.startY;
    if (!ds.active && Math.hypot(dx, dy) < 6) return;
    ds.active = true;

    if (ds.mode === 'floating' && ds.floatWin && ds.floatGeom) {
      const nx = Math.max(8 - ds.floatGeom.w * 0.5, Math.min(window.innerWidth - 80, ds.origX + dx));
      const ny = Math.max(52, Math.min(window.innerHeight - 40, ds.origY + dy));
      ds.floatGeom.x = nx;
      ds.floatGeom.y = ny;
      ds.floatWin.style.left = `${nx}px`;
      ds.floatWin.style.top = `${ny}px`;
    }

    // Show magnetic drop-zone preview (hold Shift on floating drag to move freely without docking)
    const target = e.shiftKey ? null : this._computeDropTarget(e.clientX, e.clientY, ds.panelId);
    ds.dropTarget = target;

    if (target) {
      this.dropOverlay.classList.remove('hidden');
      this.dropOverlay.style.left = `${target.preview.left}px`;
      this.dropOverlay.style.top = `${target.preview.top}px`;
      this.dropOverlay.style.width = `${target.preview.width}px`;
      this.dropOverlay.style.height = `${target.preview.height}px`;
    } else {
      this.dropOverlay.classList.add('hidden');
    }
  }

  _handlePointerUp(e) {
    const ds = this.dragState;
    this.dragState = null;
    window.removeEventListener('pointermove', this._onPointerMove);
    window.removeEventListener('pointerup', this._onPointerUp);
    this.dropOverlay.classList.add('hidden');

    if (!ds || !ds.active) return;

    if (ds.dropTarget) {
      this.dockPanel(ds.panelId, ds.dropTarget.stackId, ds.dropTarget.zone);
      return;
    }

    if (ds.mode === 'docked') {
      // Tear off docked tab into a floating window at cursor
      const dist = Math.hypot(e.clientX - ds.startX, e.clientY - ds.startY);
      if (dist > 28) {
        this.floatPanel(ds.panelId, e.clientX - 160, e.clientY - 18);
      }
    } else if (ds.mode === 'floating') {
      this._saveState();
    }
  }
}
