/**
 * Serialized message-passing adapter wrapping WebGPUClothSolver so simulation/cloth/main.js
 * drives WebGPU and WASM Worker backends through an identical event/message contract.
 */
export class WebGPUClothBridge {
  constructor(solver, renderer) {
    this.solver = solver;
    this.renderer = renderer;
    this.onmessage = null;
    this._epoch = 0;
    this._queue = Promise.resolve();
    this._pendingOps = 0;
    this._lastSnapshot = null;
    this.onInitProgress = null;
  }

  hasPendingOps() {
    return this._pendingOps > 0;
  }

  _emit(data) {
    if (this.onmessage) {
      this.onmessage({ data });
    }
  }

  _enqueue(isMutatingEpoch, fn) {
    if (isMutatingEpoch) {
      this._epoch += 1;
    }
    const callEpoch = this._epoch;
    this._pendingOps += 1;
    this._queue = this._queue
      .then(async () => {
        if (callEpoch !== this._epoch) return;
        await fn(callEpoch);
      })
      .catch((err) => {
        console.error('WebGPU cloth backend error:', err);
        this._emit({ type: 'error', message: err?.message || String(err) });
      })
      .finally(() => {
        this._pendingOps = Math.max(0, this._pendingOps - 1);
      });
  }

  postMessage(msg) {
    if (!msg) return;

    switch (msg.type) {
      case 'init': {
        this._enqueue(true, async (ep) => {
          let solverDone = 0;
          let solverTotal = 23;
          let renderDone = 0;
          let renderTotal = 10;
          const reportProgress = () => {
            if (this.onInitProgress) {
              this.onInitProgress(solverDone + renderDone, solverTotal + renderTotal);
            }
          };

          await Promise.all([
            this.solver.initPipelines((d, t) => {
              solverDone = d;
              solverTotal = t;
              reportProgress();
            }),
            this.renderer.initPipelines((d, t) => {
              renderDone = d;
              renderTotal = t;
              reportProgress();
            }),
          ]);
          if (ep !== this._epoch) return;

          if (msg.params) this.solver.setParams(msg.params);
          this.solver.initScene(
            msg.sceneId ?? 0,
            msg.nSeg ?? 20,
            msg.progressive?.hierarchyLevels ?? 2,
            { allocateProlong: false, allocateSensitivity: false }
          );
          if (msg.params) this.solver.setParams(msg.params);
          await this.solver.ensureActiveFeatures();
          if (ep !== this._epoch) return;

          const snapshot = this.solver.getStatusSnapshot();
          this._lastSnapshot = snapshot;
          this._emit({ type: 'ready', usingWebGPU: true, usingWasm: true, snapshot });

          // Populate Step 0 energy panel asynchronously without blocking first render
          this.solver.refreshInitialStats().then((statsSnap) => {
            if (ep === this._epoch) {
              this._lastSnapshot = statsSnap;
              this.solver.onAsyncStats?.(statsSnap, 0);
            }
          }).catch(() => {});
        });
        break;
      }

      case 'reset': {
        this._enqueue(true, async (ep) => {
          if (msg.params) this.solver.setParams(msg.params);
          this.solver.initScene(
            msg.sceneId ?? this.solver.sceneId,
            msg.nSeg ?? this.solver.nSeg,
            msg.progressive?.hierarchyLevels ?? 2,
            { allocateProlong: false, allocateSensitivity: false }
          );
          if (msg.params) this.solver.setParams(msg.params);
          await this.solver.ensureActiveFeatures();
          if (ep !== this._epoch) return;

          const snapshot = this.solver.getStatusSnapshot();
          this._lastSnapshot = snapshot;
          this._emit({ type: 'frame', stepMs: 0, snapshot });

          this.solver.refreshInitialStats().then((statsSnap) => {
            if (ep === this._epoch) {
              this._lastSnapshot = statsSnap;
              this.solver.onAsyncStats?.(statsSnap, 0);
            }
          }).catch(() => {});
        });
        break;
      }

      case 'setParams': {
        this._enqueue(false, async () => {
          if (msg.params) this.solver.setParams(msg.params);
          await this.solver.ensureActiveFeatures();
        });
        break;
      }

      case 'setProgressive': {
        this._enqueue(true, async (ep) => {
          this.solver.setProgressive(msg.hierarchyLevels ?? 2);
          const snapshot = await this.solver.refreshInitialStats();
          if (ep !== this._epoch) return;
          this._lastSnapshot = snapshot;
          this._emit({ type: 'frame', stepMs: 0, snapshot });
        });
        break;
      }

      case 'setTargetAngle': {
        this._enqueue(false, async (ep) => {
          this.solver.setTargetAngle(msg.angleDeg ?? 40);
          const snapshot = this.solver.getStatusSnapshot();
          if (ep !== this._epoch) return;
          this._lastSnapshot = snapshot;
          this._emit({ type: 'frame', stepMs: 0, snapshot });
        });
        break;
      }

      case 'step': {
        this._enqueue(false, async (ep) => {
          const snapshot = await this.solver.step(msg.dt ?? 0.02, msg.substeps ?? 1);
          if (ep !== this._epoch) return;
          this._lastSnapshot = snapshot;
          this._emit({ type: 'frame', stepMs: this.solver.lastSimMs, snapshot });
        });
        break;
      }

      case 'startPD': {
        this._enqueue(true, async (ep) => {
          if (msg.params) this.solver.setParams(msg.params);
          this.solver.sceneId = msg.sceneId ?? this.solver.sceneId;
          this.solver.nSeg = msg.nSeg ?? this.solver.nSeg;
          await this.solver.startProgressiveRollout(
            msg.hierarchyLevels ?? 2,
            msg.numSteps ?? 60,
            msg.dt ?? 0.02
          );
          if (ep !== this._epoch) return;
          const snapshot = this.solver.getStatusSnapshot();
          this._lastSnapshot = snapshot;
          this._emit({
            type: 'pdFrame',
            stillRunning: true,
            stepMs: 0,
            snapshot,
          });
        });
        break;
      }

      case 'stepPD': {
        this._enqueue(false, async (ep) => {
          const res = await this.solver.stepProgressiveRollout();
          if (ep !== this._epoch) return;
          this._lastSnapshot = res.snapshot;
          this._emit({
            type: 'pdFrame',
            stillRunning: res.stillRunning,
            stepMs: res.stepMs,
            snapshot: res.snapshot,
          });
        });
        break;
      }

      case 'loadRolloutFrame': {
        this._enqueue(false, async (ep) => {
          this.solver.loadRolloutFrame(msg.frameIdx ?? 0);
          const snapshot = this.solver.getStatusSnapshot();
          if (ep !== this._epoch) return;
          this._lastSnapshot = snapshot;
          this._emit({ type: 'frame', stepMs: 0, snapshot });
        });
        break;
      }

      case 'startInverseOpt': {
        this._enqueue(true, async (ep) => {
          if (msg.params) this.solver.setParams(msg.params);
          this.solver.sceneId = msg.sceneId ?? this.solver.sceneId;
          this.solver.nSeg = msg.nSeg ?? this.solver.nSeg;
          if (this.solver.sceneId === 0 && msg.targetAngle !== undefined) {
            this.solver.initScene(this.solver.sceneId, this.solver.nSeg, msg.hierarchyLevels ?? 2);
            this.solver.setTargetAngle(msg.targetAngle);
          }
          const res = await this.solver.startInverseOpt({
            hierarchyLevels: msg.hierarchyLevels ?? 2,
            paramType: msg.paramType ?? 1,
            optimizerType: msg.optimizerType ?? 1,
            numSteps: msg.numSteps ?? 30,
            dt: msg.dt ?? 0.02,
            maxIters: msg.maxIters ?? 15,
            learningRate: msg.learningRate ?? 1.25,
            lossTol: msg.lossTol ?? 1e-3,
            regWeight: msg.regWeight ?? 1e-4,
          });
          if (ep !== this._epoch) return;
          this._lastSnapshot = res.snapshot;
          this._emit({
            type: 'inverseFrame',
            stillRunning: res.stillRunning,
            stepMs: res.stepMs,
            snapshot: res.snapshot,
          });
        });
        break;
      }

      case 'stepInverseOpt': {
        this._enqueue(false, async (ep) => {
          const res = await this.solver.stepInverseOpt();
          if (ep !== this._epoch) return;
          this._lastSnapshot = res.snapshot;
          this._emit({
            type: 'inverseFrame',
            stillRunning: res.stillRunning,
            stepMs: res.stepMs,
            snapshot: res.snapshot,
          });
        });
        break;
      }

      default:
        break;
    }
  }
}
