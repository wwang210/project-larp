<script>
    import { onMount, onDestroy } from 'svelte';
    import { get } from 'svelte/store';
    import { Play, Pause, RotateCcw, Save, FolderOpen, FastForward, SkipForward, ChevronDown, Download, Upload, Check, Loader, Wifi } from 'lucide-svelte';
    import LabCanvas from './LabCanvas.svelte';
    import ModeToggle from './ModeToggle.svelte';
    import RemoteLabView from './RemoteLabView.svelte';
    import HyperparamsPopover from './HyperparamsPopover.svelte';
    import MetricsChart from './MetricsChart.svelte';
    import RewardBar from './RewardBar.svelte';
    import TestsPanel from './TestsPanel.svelte';
    import WalkthroughGraph from './WalkthroughGraph.svelte';
    import {
        walkthroughGraph,
        currentGraphLocation,
        completedObjectives,
        labMetrics,
        graphStats,
        completionPercentage,
        loadWalkthroughGraph,
        resetMetrics,
        rlConfig,
        remoteMode,
        remoteUrl
    } from '$lib/stores/lab';
    import {
        startLabAgent,
        stopLabAgent,
        resetLab,
        getLabInstances,
        setLabSpeed,
        stepLabAgent,
        setLabMode,
        labMode,
        pureRLMetrics,
        updateRLConfig
    } from '$lib/core/lab/lab-init.js';
    import { exportAllData, importAllData, getLabSaveStates, setLabSaveStates } from '$lib/core/persistence.js';
    import { feedSystem } from '$lib/stores/feed';
    import { llmState, PROVIDERS, setModel, setLLMProgress, setLLMReady, setLLMError } from '$lib/stores/llm';
    import { initBrowserLLM } from '$lib/core/llm.js';

    let isRunning = false;
    let labInitialized = false;
    let hyperparamsOpen = false;
    let howItWorksExpanded = false;

    // Mode: 'play' (LLM) or 'train' (RL)
    $: mode = $labMode === 'purerl' ? 'train' : 'play';

    // Remote mode: watch an experiment running in the Python lab (lab/) instead
    // of the in-browser emulator. The lab drives a GBA core that binjgb cannot,
    // so this is the only way to view a FireRed run from the app.
    //
    // Held in a store, not local state: switching the top-level view unmounts
    // this component, so a local `let` reset to false and dumped the user back
    // on the Game Boy emulator every time they came back from another tab.

    // LLM model state for Play mode
    let modelLoading = false;
    let modelLoadProgress = 0;
    let modelLoadMessage = '';
    $: browserModels = PROVIDERS.browser.models;
    $: selectedModel = $llmState.model;
    $: isModelReady = $llmState.status === 'ready';

    // Playback controls
    let playbackSpeed = 1;
    const speeds = [0.5, 1, 2, 4, 8];

    // Save states
    let savedStates = [];
    let showSaveStates = false;
    let autosaveEnabled = false;
    let autosaveInterval = null;

    // Algorithm options (for future PPO etc)
    const algorithms = [
        { id: 'reinforce', label: 'REINFORCE' },
        // { id: 'ppo', label: 'PPO' }, // Future
    ];
    let selectedAlgorithm = 'reinforce';
    let showAlgorithmDropdown = false;

    // Guide context for Play mode
    $: guideContext = buildGuideContext($currentGraphLocation, $walkthroughGraph, $completedObjectives);

    function buildGuideContext(locationName, graph, completed) {
        if (!graph?.nodes?.length || !locationName) return null;

        const location = graph.nodes.find(n =>
            n.type === 'location' &&
            (n.name.toLowerCase() === locationName.toLowerCase() ||
             n.name.toLowerCase().includes(locationName.toLowerCase()))
        );

        if (!location) return null;

        const objectives = [];
        for (const edge of graph.edges) {
            if (edge.from === location.id && edge.type === 'contains') {
                const target = graph.nodes.find(n => n.id === edge.to);
                if (target?.type === 'objective' && !completed.has(target.name)) {
                    objectives.push(target);
                }
            }
        }

        return {
            location: location.name,
            description: location.description || '',
            objectives: objectives.slice(0, 4)
        };
    }

    onMount(async () => {
        await loadWalkthroughGraph();
        // Load saved states
        try {
            const stored = localStorage.getItem('tesserack_lab_states');
            if (stored) savedStates = JSON.parse(stored);
            // Restore autosave preference
            autosaveEnabled = localStorage.getItem('tesserack_autosave') === 'true';
        } catch (e) {}
    });

    onDestroy(() => {
        if (isRunning) stopLabAgent();
        if (autosaveInterval) clearInterval(autosaveInterval);
    });

    // Handle autosave toggle
    $: {
        if (autosaveEnabled && labInitialized) {
            if (!autosaveInterval) {
                autosaveInterval = setInterval(() => {
                    if (labInitialized && isRunning) {
                        saveState();
                    }
                }, 30000); // Every 30 seconds
            }
            localStorage.setItem('tesserack_autosave', 'true');
        } else {
            if (autosaveInterval) {
                clearInterval(autosaveInterval);
                autosaveInterval = null;
            }
            localStorage.setItem('tesserack_autosave', 'false');
        }
    }

    function handleLabInitialized() {
        labInitialized = true;
        feedSystem('Lab ready. Select Play or Train mode.');
    }

    function handleModeChange(event) {
        const newMode = event.detail.mode;
        if (isRunning) {
            stopLabAgent();
            isRunning = false;
        }
        setLabMode(newMode === 'train' ? 'purerl' : 'llm');
    }

    async function loadBrowserModel() {
        if (modelLoading) return;

        modelLoading = true;
        modelLoadProgress = 0;
        modelLoadMessage = 'Initializing...';
        feedSystem('Loading browser AI model...');

        try {
            await initBrowserLLM(selectedModel, (progress) => {
                modelLoadProgress = progress.progress || 0;
                modelLoadMessage = progress.text || 'Loading...';
                setLLMProgress(progress);
                if (progress.progress < 1) {
                    const pct = Math.round(progress.progress * 100);
                    if (pct % 10 === 0) {
                        feedSystem(`Downloading model: ${pct}%`);
                    }
                }
            });
            setLLMReady();
            feedSystem('AI model loaded!');
        } catch (err) {
            console.error('Model load failed:', err);
            setLLMError(err);
            feedSystem(`Model load failed: ${err.message}`);
        } finally {
            modelLoading = false;
        }
    }

    function handleModelChange(e) {
        setModel(e.target.value);
    }

    async function toggleRun() {
        if (!labInitialized) {
            feedSystem('Please wait for Lab to initialize...');
            return;
        }

        // For Play mode, check if LLM model is ready
        if (mode === 'play' && get(llmState).status !== 'ready') {
            // Auto-load the model if not ready
            await loadBrowserModel();
            // Check store directly after loading (use get() for synchronous read)
            if (get(llmState).status !== 'ready') {
                feedSystem('Cannot start: model failed to load');
                return;
            }
        }

        isRunning = !isRunning;

        if (isRunning) {
            startLabAgent();
            feedSystem(mode === 'train' ? 'Training started...' : 'Playing with LLM guidance...');
        } else {
            stopLabAgent();
            feedSystem('Paused.');
        }
    }

    function handleReset() {
        stopLabAgent();
        resetLab();
        resetMetrics();
        isRunning = false;
        feedSystem('Reset complete.');
    }

    function stepOnce() {
        if (!labInitialized || isRunning) return;
        stepLabAgent();
    }

    function cycleSpeed() {
        const idx = speeds.indexOf(playbackSpeed);
        playbackSpeed = speeds[(idx + 1) % speeds.length];
        setLabSpeed(playbackSpeed);
    }

    // Save/Load state helpers
    function uint8ArrayToBase64(arr) {
        let binary = '';
        for (let i = 0; i < arr.byteLength; i++) {
            binary += String.fromCharCode(arr[i]);
        }
        return btoa(binary);
    }

    function base64ToUint8Array(base64) {
        const binary = atob(base64);
        const arr = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) {
            arr[i] = binary.charCodeAt(i);
        }
        return arr;
    }

    async function saveState() {
        if (!labInitialized) return;
        const { emulator } = getLabInstances();
        if (!emulator) return;

        try {
            const state = emulator.saveState();
            const newState = {
                id: Date.now(),
                name: `State ${savedStates.length + 1}`,
                timestamp: new Date().toISOString(),
                location: $currentGraphLocation,
                data: uint8ArrayToBase64(state)
            };
            savedStates = [...savedStates, newState];
            localStorage.setItem('tesserack_lab_states', JSON.stringify(savedStates));
            feedSystem(`Saved: ${newState.name}`);
        } catch (e) {
            feedSystem(`Save failed: ${e.message}`);
        }
    }

    async function loadState(state) {
        if (!labInitialized) return;
        const { emulator } = getLabInstances();
        if (!emulator) return;

        try {
            emulator.loadState(base64ToUint8Array(state.data));
            feedSystem(`Loaded: ${state.name}`);
            showSaveStates = false;
        } catch (e) {
            feedSystem(`Load failed: ${e.message}`);
        }
    }

    function deleteState(state) {
        savedStates = savedStates.filter(s => s.id !== state.id);
        localStorage.setItem('tesserack_lab_states', JSON.stringify(savedStates));
    }

    // Export all data (training data + save states)
    async function handleExport() {
        try {
            feedSystem('Exporting data...');
            const data = await exportAllData();
            const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `tesserack-backup-${new Date().toISOString().slice(0, 10)}.json`;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
            feedSystem(`Exported ${data.labSaveStates?.length || 0} save states + training data`);
        } catch (err) {
            feedSystem(`Export failed: ${err.message}`);
        }
    }

    // Import data from file
    function handleImportClick() {
        const input = document.createElement('input');
        input.type = 'file';
        input.accept = '.json';
        input.onchange = async (e) => {
            const file = e.target.files?.[0];
            if (!file) return;

            try {
                feedSystem('Importing data...');
                const text = await file.text();
                const data = JSON.parse(text);

                if (!data.version) {
                    feedSystem('Invalid backup file format');
                    return;
                }

                await importAllData(data);

                // Reload Lab save states into local variable
                savedStates = getLabSaveStates();

                feedSystem(`Imported ${data.labSaveStates?.length || 0} save states + training data`);
            } catch (err) {
                feedSystem(`Import failed: ${err.message}`);
            }
        };
        input.click();
    }

    function handleHyperparamsApply(event) {
        const { learningRate, rolloutSize, gamma } = event.detail;
        updateRLConfig({ learningRate, rolloutSize, gamma });
    }

    // Format helpers
    function formatReward(r) {
        if (r > 0) return '+' + r.toFixed(3);
        if (r < 0) return r.toFixed(3);
        return '0.000';
    }

    function rewardClass(r) {
        if (r > 0) return 'positive';
        if (r < 0) return 'negative';
        return 'neutral';
    }
</script>

<div class="lab-view">
    <!-- Header -->
    <header class="lab-header">
        <div class="header-left">
            <ModeToggle {mode} disabled={isRunning || $remoteMode} on:change={handleModeChange} />

            <button
                class="header-btn remote-toggle"
                class:active={$remoteMode}
                on:click={() => remoteMode.set(!$remoteMode)}
                title="Remote lab - watch an experiment running in lab/ over WebSocket"
            >
                <Wifi size={16} />
                <span>Remote</span>
            </button>

            {#if $remoteMode}
                <input
                    class="remote-url"
                    bind:value={$remoteUrl}
                    spellcheck="false"
                    title="WebSocket address of the lab server"
                />
            {/if}

            {#if mode === 'train' && !$remoteMode}
                <!-- Algorithm Dropdown -->
                <div class="algorithm-dropdown">
                    <button
                        class="dropdown-trigger"
                        on:click={() => showAlgorithmDropdown = !showAlgorithmDropdown}
                        disabled={isRunning}
                    >
                        <span>{algorithms.find(a => a.id === selectedAlgorithm)?.label}</span>
                        <ChevronDown size={14} />
                    </button>
                    {#if showAlgorithmDropdown}
                        <div class="dropdown-menu">
                            {#each algorithms as algo}
                                <button
                                    class="dropdown-item"
                                    class:active={selectedAlgorithm === algo.id}
                                    on:click={() => { selectedAlgorithm = algo.id; showAlgorithmDropdown = false; }}
                                >
                                    {algo.label}
                                </button>
                            {/each}
                        </div>
                    {/if}
                </div>

                <HyperparamsPopover
                    bind:open={hyperparamsOpen}
                    disabled={isRunning}
                    on:apply={handleHyperparamsApply}
                />
            {/if}
        </div>

        <div class="header-right">
            <!-- These drive the in-browser lab; in remote mode the Python
                 harness owns the run, and RemoteLabView sends pause/resume. -->
            {#if !$remoteMode}
            <label class="header-btn autosave-toggle" title="Auto-save every 30s while running">
                <input type="checkbox" bind:checked={autosaveEnabled} />
                <span>Auto</span>
            </label>
            <button class="header-btn" on:click={saveState} title="Save state">
                <Save size={16} />
            </button>
            <div class="save-states-container">
                <button
                    class="header-btn"
                    class:active={showSaveStates}
                    on:click={() => showSaveStates = !showSaveStates}
                    title="Load state"
                >
                    <FolderOpen size={16} />
                </button>
                {#if showSaveStates}
                    <div class="states-dropdown">
                        {#if savedStates.length > 0}
                            {#each savedStates as state}
                                <div class="state-item">
                                    <button class="state-load" on:click={() => loadState(state)}>
                                        <span class="state-name">{state.name}</span>
                                        <span class="state-location">{state.location}</span>
                                    </button>
                                    <button class="state-delete" on:click={() => deleteState(state)}>×</button>
                                </div>
                            {/each}
                        {:else}
                            <div class="states-empty">No saved states</div>
                        {/if}
                    </div>
                {/if}
            </div>

            <button class="header-btn" on:click={handleExport} title="Export all data">
                <Download size={16} />
            </button>
            <button class="header-btn" on:click={handleImportClick} title="Import data">
                <Upload size={16} />
            </button>

            <div class="header-divider"></div>

            <button class="header-btn speed" on:click={cycleSpeed} title="Playback speed">
                <FastForward size={16} />
                <span>{playbackSpeed}x</span>
            </button>
            <button
                class="header-btn"
                on:click={stepOnce}
                disabled={isRunning || !labInitialized}
                title="Step once"
            >
                <SkipForward size={16} />
            </button>
            <button class="header-btn" on:click={handleReset} title="Reset">
                <RotateCcw size={16} />
            </button>

            <button class="run-btn" class:running={isRunning} on:click={toggleRun}>
                {#if isRunning}
                    <Pause size={18} />
                    <span>Pause</span>
                {:else}
                    <Play size={18} />
                    <span>Run</span>
                {/if}
            </button>
            {/if}
        </div>
    </header>

    {#if $remoteMode}
        <div class="remote-wrapper">
            <RemoteLabView wsUrl={$remoteUrl} />
        </div>
    {:else}
    <!-- Main Content -->
    <div class="main-content">
        <!-- Game Column (60%) -->
        <div class="game-area">
            <div class="game-container">
                <div class="container-label">Game View</div>
                <div class="canvas-wrapper">
                    <LabCanvas on:initialized={handleLabInitialized} />
                </div>
            </div>
        </div>

        <!-- Metrics Panel (40%) -->
        <div class="metrics-panel">
            {#if mode === 'train'}
                <!-- Train Mode: How it Works (Collapsible) -->
                <button class="how-it-works-toggle" on:click={() => howItWorksExpanded = !howItWorksExpanded}>
                    <span class="section-header">REINFORCE Training</span>
                    <ChevronDown size={14} class="toggle-icon {howItWorksExpanded ? 'expanded' : ''}" />
                </button>
                {#if howItWorksExpanded}
                    <p class="how-desc">
                        Pure reinforcement learning with REINFORCE. The agent samples actions from a policy network, collects rewards from game events (movement, new maps, badges), and updates weights via policy gradient after each rollout.
                    </p>
                {/if}

                <div class="metrics-divider"></div>

                <!-- Train Mode Metrics -->
                <div class="metrics-section">
                    <div class="metric-row">
                        <span class="metric-label">Step</span>
                        <span class="metric-value mono">{$pureRLMetrics.step.toLocaleString()}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Action</span>
                        <span class="metric-value action-badge">{$pureRLMetrics.action || '-'}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Updates</span>
                        <span class="metric-value mono">{$pureRLMetrics.trainSteps}</span>
                    </div>
                </div>

                <div class="metrics-divider"></div>

                <div class="metrics-section">
                    <div class="metric-row">
                        <span class="metric-label">Buffer</span>
                        <span class="metric-value mono">{$pureRLMetrics.bufferFill}/{$pureRLMetrics.bufferSize}</span>
                    </div>
                    <div class="buffer-bar">
                        <div
                            class="buffer-fill"
                            style="width: {($pureRLMetrics.bufferFill / $pureRLMetrics.bufferSize) * 100}%"
                        ></div>
                    </div>
                </div>

                <div class="metrics-divider"></div>

                <div class="metrics-section">
                    <div class="metric-row">
                        <span class="metric-label">Avg Return</span>
                        <span class="metric-value mono {rewardClass($pureRLMetrics.avgRawReturn)}">
                            {formatReward($pureRLMetrics.avgRawReturn)}
                        </span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Entropy</span>
                        <span class="metric-value mono">{$pureRLMetrics.policyEntropy.toFixed(3)}</span>
                    </div>
                </div>

                <div class="metrics-divider"></div>

                <!-- Chart -->
                <div class="chart-section">
                    <MetricsChart history={$pureRLMetrics.history} />
                </div>

                <div class="metrics-divider"></div>

                <!-- Reward Breakdown -->
                <div class="reward-section">
                    <div class="section-header">Reward Breakdown</div>
                    <RewardBar breakdown={$pureRLMetrics.breakdown} />
                </div>

                <div class="metrics-divider"></div>

                <!-- Tests Panel -->
                <TestsPanel
                    currentLocation={$pureRLMetrics.currentLocation}
                    bundleInfo={$pureRLMetrics.bundleInfo}
                    firedTests={$pureRLMetrics.firedTests || []}
                    totalRewards={$pureRLMetrics.totalRewards || { tier1: 0, tier2: 0, tier3: 0, penalties: 0, total: 0 }}
                    completedObjectives={$pureRLMetrics.completedObjectives || []}
                />

            {:else}
                <!-- Play Mode: How it Works (Collapsible) -->
                <button class="how-it-works-toggle" on:click={() => howItWorksExpanded = !howItWorksExpanded}>
                    <span class="section-header">LLM-Guided Agent</span>
                    <ChevronDown size={14} class="toggle-icon {howItWorksExpanded ? 'expanded' : ''}" />
                </button>
                {#if howItWorksExpanded}
                    <p class="how-desc">
                        A browser-based LLM reads the game state (location, party, items) and strategy guide context to generate action plans. The agent executes these plans while tracking progress toward walkthrough objectives.
                    </p>
                {/if}

                <div class="metrics-divider"></div>

                <!-- Play Mode: Model Configuration -->
                <div class="metrics-section model-config">
                    <div class="section-header">Browser Model</div>
                    <div class="model-select-row">
                        <select
                            value={selectedModel}
                            on:change={handleModelChange}
                            disabled={modelLoading || isRunning}
                        >
                            {#each browserModels as model}
                                <option value={model.id}>{model.name} ({model.size})</option>
                            {/each}
                        </select>
                        {#if isModelReady}
                            <span class="model-status ready"><Check size={14} /> Ready</span>
                        {:else if modelLoading}
                            <span class="model-status loading"><Loader size={14} class="spin" /> {Math.round(modelLoadProgress * 100)}%</span>
                        {:else}
                            <button class="load-btn" on:click={loadBrowserModel} disabled={isRunning}>
                                <Download size={14} />
                                <span>Load</span>
                            </button>
                        {/if}
                    </div>
                    {#if modelLoading}
                        <div class="model-progress">
                            <div class="model-progress-fill" style="width: {modelLoadProgress * 100}%"></div>
                        </div>
                        <div class="model-progress-text">{modelLoadMessage}</div>
                    {/if}
                </div>

                <div class="metrics-divider"></div>

                <!-- Play Mode Metrics -->
                <div class="metrics-section">
                    <div class="metric-row">
                        <span class="metric-label">Steps</span>
                        <span class="metric-value mono">{$labMetrics.totalSteps.toLocaleString()}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">LLM Calls</span>
                        <span class="metric-value mono">{$labMetrics.llmCalls}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Objectives</span>
                        <span class="metric-value mono">{$labMetrics.objectivesCompleted}/{$graphStats.objectives}</span>
                    </div>
                </div>

                <div class="metrics-divider"></div>

                <!-- Guide Context -->
                <div class="guide-section">
                    <div class="guide-header">Current Guide Context</div>
                    {#if guideContext}
                        <div class="guide-location">{guideContext.location}</div>
                        {#if guideContext.description}
                            <p class="guide-desc">{guideContext.description}</p>
                        {/if}
                        {#if guideContext.objectives.length > 0}
                            <ul class="guide-objectives">
                                {#each guideContext.objectives as obj}
                                    <li>{obj.name}</li>
                                {/each}
                            </ul>
                        {/if}
                    {:else}
                        <p class="guide-empty">No context for current location</p>
                    {/if}
                </div>
            {/if}
        </div>
    </div>

    <!-- Map Row -->
    <div class="map-row">
        <div class="map-container">
            <div class="container-label">Kanto Map</div>
            <div class="map-wrapper">
                <WalkthroughGraph
                    graphData={$walkthroughGraph}
                    currentLocation={$currentGraphLocation}
                    completedObjectives={$completedObjectives}
                />
            </div>
        </div>
    </div>

    <!-- Bottom Bar (Play mode only) -->
    {#if mode === 'play'}
        <div class="bottom-bar">
            <div class="progress-bar-container">
                <div class="progress-bar">
                    <div class="progress-fill" style="width: {$completionPercentage}%"></div>
                </div>
                <span class="progress-label">{$completionPercentage}% complete</span>
            </div>
        </div>
    {/if}
    {/if}
</div>

<style>
    .lab-view {
        display: flex;
        flex-direction: column;
        height: 100%;
        gap: 8px;
        padding: 8px;
        background: var(--bg-main);
    }

    /* Header */
    .lab-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 8px 12px;
        background: var(--bg-panel);
        border-radius: 8px;
        gap: 8px;
        flex-wrap: wrap;
        position: relative;
        z-index: 10;
    }

    .header-left, .header-right {
        display: flex;
        align-items: center;
        gap: 6px;
        flex-shrink: 0;
    }

    .header-left {
        flex-wrap: wrap;
    }

    .header-btn {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 4px;
        padding: 8px;
        border: none;
        border-radius: 6px;
        background: var(--bg-input);
        color: var(--text-secondary);
        cursor: pointer;
        transition: all 0.15s;
    }

    .header-btn:hover:not(:disabled) {
        background: var(--bg-panel);
        color: var(--text-primary);
    }

    .header-btn:disabled {
        opacity: 0.4;
        cursor: not-allowed;
    }

    .header-btn.active {
        background: var(--accent-primary);
        color: white;
    }

    .header-btn.speed {
        padding: 6px 10px;
        font-size: 11px;
        font-weight: 600;
    }

    .autosave-toggle {
        cursor: pointer;
        padding: 6px 10px;
        gap: 6px;
    }

    .autosave-toggle input[type="checkbox"] {
        appearance: none;
        width: 14px;
        height: 14px;
        border: 1.5px solid var(--border-color);
        border-radius: 3px;
        background: var(--bg-input);
        cursor: pointer;
        transition: all 0.15s;
        margin: 0;
    }

    .autosave-toggle input[type="checkbox"]:checked {
        background: var(--accent-primary);
        border-color: var(--accent-primary);
    }

    .autosave-toggle input[type="checkbox"]:checked::after {
        content: '✓';
        display: block;
        color: white;
        font-size: 10px;
        line-height: 11px;
        text-align: center;
    }

    .autosave-toggle span {
        font-size: 11px;
        font-weight: 500;
    }

    .autosave-toggle:hover input[type="checkbox"] {
        border-color: var(--text-muted);
    }

    /* Responsive header */
    @media (max-width: 800px) {
        .lab-header {
            padding: 6px 8px;
        }

        .header-left, .header-right {
            gap: 4px;
        }

        .header-btn {
            padding: 6px;
        }

        .run-btn {
            padding: 6px 10px;
        }

        .run-btn span {
            display: none;
        }

        .header-divider {
            display: none;
        }
    }

    .header-divider {
        width: 1px;
        height: 24px;
        background: var(--border-color);
    }

    .run-btn {
        display: flex;
        align-items: center;
        gap: 4px;
        padding: 8px 12px;
        border: none;
        border-radius: 6px;
        background: var(--accent-primary);
        color: white;
        flex-shrink: 0;
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.15s;
    }

    .run-btn:hover {
        filter: brightness(1.1);
    }

    .run-btn.running {
        background: #e17055;
    }

    /* Algorithm Dropdown */
    .algorithm-dropdown {
        position: relative;
    }

    .dropdown-trigger {
        display: flex;
        align-items: center;
        gap: 6px;
        padding: 6px 12px;
        border: 1px solid var(--border-color);
        border-radius: 6px;
        background: var(--bg-input);
        color: var(--text-primary);
        font-size: 12px;
        font-weight: 500;
        cursor: pointer;
    }

    .dropdown-trigger:disabled {
        opacity: 0.6;
        cursor: not-allowed;
    }

    .dropdown-menu {
        position: absolute;
        top: calc(100% + 4px);
        left: 0;
        min-width: 120px;
        background: var(--bg-panel);
        border: 1px solid var(--border-color);
        border-radius: 6px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
        z-index: 100;
        overflow: hidden;
    }

    .dropdown-item {
        display: block;
        width: 100%;
        padding: 8px 12px;
        border: none;
        background: transparent;
        color: var(--text-secondary);
        font-size: 12px;
        text-align: left;
        cursor: pointer;
    }

    .dropdown-item:hover {
        background: var(--bg-input);
        color: var(--text-primary);
    }

    .dropdown-item.active {
        background: var(--accent-primary);
        color: white;
    }

    /* Save States */
    .save-states-container {
        position: relative;
    }

    .states-dropdown {
        position: absolute;
        top: calc(100% + 4px);
        right: 0;
        width: 180px;
        max-height: 200px;
        overflow-y: auto;
        background: var(--bg-panel);
        border: 1px solid var(--border-color);
        border-radius: 6px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
        z-index: 100;
    }

    .state-item {
        display: flex;
        align-items: center;
        border-bottom: 1px solid var(--border-color);
    }

    .state-item:last-child {
        border-bottom: none;
    }

    .state-load {
        flex: 1;
        display: flex;
        flex-direction: column;
        align-items: flex-start;
        padding: 8px 10px;
        background: none;
        border: none;
        cursor: pointer;
        color: var(--text-primary);
    }

    .state-load:hover {
        background: var(--bg-input);
    }

    .state-name {
        font-size: 12px;
        font-weight: 500;
    }

    .state-location {
        font-size: 10px;
        color: var(--text-muted);
    }

    .state-delete {
        padding: 8px;
        background: none;
        border: none;
        color: var(--text-muted);
        cursor: pointer;
        font-size: 16px;
    }

    .state-delete:hover {
        color: #d63031;
    }

    .states-empty {
        padding: 12px;
        text-align: center;
        color: var(--text-muted);
        font-size: 12px;
    }

    /* Main Content */
    .remote-wrapper {
        flex: 1;
        min-height: 0;
        padding: 12px;
        display: flex;
    }

    .remote-toggle.active {
        background: var(--accent-primary);
        color: white;
    }

    .remote-url {
        background: var(--bg-input);
        border: 1px solid var(--border-color);
        border-radius: 4px;
        color: var(--text-primary);
        font-family: ui-monospace, monospace;
        font-size: 11px;
        padding: 5px 8px;
        width: 190px;
    }

    .main-content {
        flex: 1;
        display: flex;
        gap: 8px;
        min-height: 0;
    }

    .game-area {
        flex: 6;
        display: flex;
        flex-direction: column;
        min-height: 0;
    }

    .game-container {
        flex: 1;
        display: flex;
        flex-direction: column;
        background: var(--bg-panel);
        border-radius: 8px;
        overflow: hidden;
        min-height: 0;
    }

    /* Map Row */
    .map-row {
        flex-shrink: 0;
        height: 280px;
    }

    .map-container {
        height: 100%;
        display: flex;
        flex-direction: column;
        background: var(--bg-panel);
        border-radius: 8px;
        overflow: hidden;
    }

    .container-label {
        flex-shrink: 0;
        padding: 8px 12px;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: var(--text-muted);
        background: var(--bg-input);
        border-bottom: 1px solid var(--border-color);
    }

    .canvas-wrapper {
        flex: 1;
        display: flex;
        align-items: center;
        justify-content: center;
        min-height: 0;
        overflow: hidden;
        padding: 0;
    }

    .canvas-wrapper :global(.lab-canvas-container) {
        width: auto;
        height: 100%;
        max-width: 100%;
    }

    .map-wrapper {
        flex: 1;
        min-height: 0;
        height: 100%;
    }

    /* Metrics Panel */
    .metrics-panel {
        flex: 2.5;
        display: flex;
        flex-direction: column;
        gap: 8px;
        padding: 12px;
        background: var(--bg-panel);
        border-radius: 8px;
        overflow-y: auto;
        min-width: 200px;
    }

    .metrics-section {
        display: flex;
        flex-direction: column;
        gap: 8px;
    }

    .metrics-divider {
        height: 1px;
        background: var(--border-color);
        margin: 4px 0;
    }

    .metric-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
    }

    .metric-label {
        font-size: 12px;
        color: var(--text-muted);
    }

    .metric-value {
        font-size: 13px;
        font-weight: 600;
        color: var(--text-primary);
    }

    .metric-value.mono {
        font-family: 'Monaco', 'Menlo', monospace;
    }

    .metric-value.positive {
        color: #00b894;
    }

    .metric-value.negative {
        color: #d63031;
    }

    .action-badge {
        display: inline-block;
        padding: 2px 8px;
        background: var(--accent-primary);
        color: white;
        border-radius: 4px;
        font-size: 11px;
        text-transform: uppercase;
    }

    .buffer-bar {
        width: 100%;
        height: 6px;
        background: var(--bg-input);
        border-radius: 3px;
        overflow: hidden;
    }

    .buffer-fill {
        height: 100%;
        background: var(--accent-primary);
        border-radius: 3px;
        transition: width 0.15s ease-out;
    }

    .chart-section {
        flex: 1;
        min-height: 180px;
    }

    /* Guide Section (Play mode) */
    .guide-section {
        flex: 1;
        display: flex;
        flex-direction: column;
        gap: 8px;
    }

    .guide-header {
        font-size: 11px;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .guide-location {
        font-size: 14px;
        font-weight: 600;
        color: var(--accent-primary);
    }

    .guide-desc {
        font-size: 12px;
        color: var(--text-secondary);
        margin: 0;
        line-height: 1.5;
    }

    .guide-objectives {
        margin: 0;
        padding-left: 16px;
        font-size: 12px;
        color: var(--text-secondary);
    }

    .guide-objectives li {
        margin: 4px 0;
    }

    .guide-empty {
        font-size: 12px;
        color: var(--text-muted);
        font-style: italic;
        margin: 0;
    }

    /* How It Works (Collapsible) */
    .how-it-works-toggle {
        display: flex;
        align-items: center;
        justify-content: space-between;
        width: 100%;
        padding: 0;
        background: none;
        border: none;
        cursor: pointer;
        color: var(--text-secondary);
    }

    .how-it-works-toggle:hover {
        color: var(--text-primary);
    }

    .how-it-works-toggle :global(.toggle-icon) {
        transition: transform 0.2s;
    }

    .how-it-works-toggle :global(.toggle-icon.expanded) {
        transform: rotate(180deg);
    }

    .how-desc {
        font-size: 12px;
        color: var(--text-secondary);
        line-height: 1.5;
        margin: 4px 0 0 0;
    }

    /* Model Configuration */
    .model-config {
        gap: 10px;
    }

    .section-header {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: var(--text-muted);
    }

    .model-select-row {
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .model-select-row select {
        flex: 1;
        padding: 8px 10px;
        background: var(--bg-input);
        border: 1px solid var(--border-color);
        border-radius: 6px;
        color: var(--text-primary);
        font-size: 12px;
        cursor: pointer;
    }

    .model-select-row select:disabled {
        opacity: 0.6;
        cursor: not-allowed;
    }

    .model-select-row select:focus {
        outline: none;
        border-color: var(--accent-primary);
    }

    .model-status {
        display: flex;
        align-items: center;
        gap: 4px;
        font-size: 11px;
        font-weight: 500;
        padding: 4px 8px;
        border-radius: 4px;
        white-space: nowrap;
    }

    .model-status.ready {
        color: #00b894;
        background: rgba(0, 184, 148, 0.1);
    }

    .model-status.loading {
        color: var(--accent-primary);
        background: rgba(116, 185, 255, 0.1);
    }

    .model-status.loading :global(svg) {
        animation: spin 1s linear infinite;
    }

    @keyframes spin {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }

    .load-btn {
        display: flex;
        align-items: center;
        gap: 4px;
        padding: 6px 12px;
        background: var(--accent-primary);
        color: white;
        border: none;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 500;
        cursor: pointer;
        transition: filter 0.15s;
        white-space: nowrap;
    }

    .load-btn:hover:not(:disabled) {
        filter: brightness(1.1);
    }

    .load-btn:disabled {
        opacity: 0.5;
        cursor: not-allowed;
    }

    .model-progress {
        width: 100%;
        height: 4px;
        background: var(--bg-input);
        border-radius: 2px;
        overflow: hidden;
    }

    .model-progress-fill {
        height: 100%;
        background: var(--accent-primary);
        border-radius: 2px;
        transition: width 0.2s ease-out;
    }

    .model-progress-text {
        font-size: 10px;
        color: var(--text-muted);
        text-overflow: ellipsis;
        overflow: hidden;
        white-space: nowrap;
    }

    /* Bottom Bar */
    .bottom-bar {
        flex-shrink: 0;
    }

    .progress-bar-container {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 12px 16px;
        background: var(--bg-panel);
        border-radius: 8px;
    }

    .progress-bar {
        flex: 1;
        height: 8px;
        background: var(--bg-input);
        border-radius: 4px;
        overflow: hidden;
    }

    .progress-fill {
        height: 100%;
        background: var(--accent-primary);
        border-radius: 4px;
        transition: width 0.3s ease-out;
    }

    .progress-label {
        font-size: 12px;
        font-weight: 600;
        color: var(--text-secondary);
        white-space: nowrap;
    }
</style>
