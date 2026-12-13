/**
 * Limited-Memory BFGS (L-BFGS) Optimizer for TensorFlow.js
 * Supports crossing-free CCD step filtering and Armijo backtracking line search.
 * Assumes 'tf' is available globally (e.g. via CDN).
 */
export class OptimizerLbfgs {
  constructor(learningRate) {
    this.learningRate = learningRate;
    this.m = 10; // History size
    this.history = [];
    this.lastX = null;
    this.lastGrad = null;
    this.lastStepClamped = false;
  }

  /**
   * Computes gradients for the given loss function.
   * @param {Function} lossFunction - Function that returns a scalar tensor.
   */
  computeGradients(lossFunction) {
    return tf.variableGrads(lossFunction);
  }

  /**
   * Applies gradients to variables.
   * When `options.maxSafeStepFn` and/or `lossFunction` are provided, performs
   * CCD-filtered Armijo backtracking line search on (0, alphaMax].
   *
   * @param {Object} grads - Gradients returned by computeGradients or custom grad map.
   * @param {Function} [lossFunction] - Function returning scalar loss (number or tf.Tensor).
   * @param {Object} [options] - Optional { maxSafeStepFn, currentLoss }.
   */
  applyGradients(grads, lossFunction = null, options = null) {
    this.lastStepClamped = false;
    const maxSafeStepFn = options && options.maxSafeStepFn;

    tf.tidy(() => {
      const varNames = Object.keys(grads).sort();
      const allVars = tf.engine().state.registeredVariables;

      const trainableVars = [];
      const gradTensors = [];
      varNames.forEach((name) => {
        if (allVars[name]) {
          trainableVars.push(allVars[name]);
          gradTensors.push(grads[name]);
        }
      });

      if (trainableVars.length === 0) return;

      const x = tf.concat(trainableVars.map((v) => v.flatten()));
      const g = tf.concat(gradTensors.map((t) => t.flatten()));

      if (this.lastX) {
        const s = x.sub(this.lastX);
        const y = g.sub(this.lastGrad);
        const ys = y.dot(s);

        if (ys.dataSync()[0] > 1e-8) {
          const rho = tf.div(1.0, ys);
          this.history.push({
            s: tf.keep(s),
            y: tf.keep(y),
            rho: tf.keep(rho),
          });
          if (this.history.length > this.m) {
            const old = this.history.shift();
            tf.dispose([old.s, old.y, old.rho]);
          }
        }
      }

      let q = g;
      const alphas = [];
      for (let i = this.history.length - 1; i >= 0; i--) {
        const { s, y, rho } = this.history[i];
        const alpha = rho.mul(s.dot(q));
        alphas[i] = alpha;
        q = q.sub(y.mul(alpha));
      }

      let r = q;
      if (this.history.length > 0) {
        const { s, y } = this.history[this.history.length - 1];
        const gamma = s.dot(y).div(y.dot(y));
        r = r.mul(gamma);
      }

      for (let i = 0; i < this.history.length; i++) {
        const { s, y, rho } = this.history[i];
        const beta = rho.mul(y.dot(r));
        r = r.add(s.mul(alphas[i].sub(beta)));
      }

      // Check descent condition; fall back to steepest descent if needed
      let direction = r.neg();
      const gDotD = g.dot(direction).dataSync()[0];
      if (!(gDotD < 0)) {
        direction = g.neg();
      }

      const baseStep = direction.mul(this.learningRate);

      const assignFlat = (flatTensor) => {
        let offset = 0;
        trainableVars.forEach((v) => {
          const size = v.shape.reduce((a, b) => a * b, 1);
          const newVal = flatTensor.slice([offset], [size]).reshape(v.shape);
          v.assign(newVal);
          offset += size;
        });
      };

      let alphaMax = 1.0;
      if (maxSafeStepFn && trainableVars.length === 1) {
        const xArr = x.dataSync();
        const dxArr = baseStep.dataSync();
        const res = maxSafeStepFn(xArr, dxArr);
        if (res.collided && res.alphaMax < 1.0) {
          alphaMax = res.alphaMax;
          this.lastStepClamped = true;
        }
      }

      let alpha = alphaMax;

      // Armijo backtracking line search when lossFunction is available and CCD/polygonal mode is active
      if (lossFunction && maxSafeStepFn) {
        const evalLoss = () => {
          const val = lossFunction();
          return typeof val === 'number' ? val : val.dataSync()[0];
        };

        const f0 =
          options && typeof options.currentLoss === 'number' ? options.currentLoss : evalLoss();
        const slope = g.dot(baseStep).dataSync()[0];
        const c1 = 1e-4;

        let accepted = false;
        for (let bt = 0; bt < 8; bt++) {
          const xTry = x.add(baseStep.mul(alpha));
          assignFlat(xTry);
          const fTry = evalLoss();
          if (Number.isFinite(fTry) && fTry <= f0 + c1 * alpha * slope) {
            accepted = true;
            break;
          }
          alpha *= 0.5;
          if (alpha < 1e-6) break;
        }
        if (!accepted) {
          // Restore best tiny step or original x if even tiny step didn't decrease
          assignFlat(x.add(baseStep.mul(alpha)));
        }
      } else {
        const xNew = x.add(baseStep.mul(alpha));
        assignFlat(xNew);
      }

      if (this.lastX) tf.dispose(this.lastX);
      if (this.lastGrad) tf.dispose(this.lastGrad);
      this.lastX = tf.keep(x);
      this.lastGrad = tf.keep(g);
    });
  }

  /**
   * Updates the learning rate.
   * @param {number} lr
   */
  setLearningRate(lr) {
    this.learningRate = lr;
    this.history.forEach((h) => tf.dispose([h.s, h.y, h.rho]));
    this.history = [];
    if (this.lastX) tf.dispose(this.lastX);
    if (this.lastGrad) tf.dispose(this.lastGrad);
    this.lastX = null;
    this.lastGrad = null;
  }
}
