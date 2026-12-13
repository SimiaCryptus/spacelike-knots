/**
 * QQN (Quasi-Newton Quadratic) Optimizer for TensorFlow.js
 * Combines L-BFGS with a quadratic path line search and optional crossing-free CCD filtering.
 * Assumes 'tf' is available globally.
 */
export class OptimizerQQN {
  constructor(learningRate = 0.01) {
    this.learningRate = learningRate;
    this.m = 10; // History size
    this.history = [];
    this.lastX = null;
    this.lastGrad = null;
    this.epsilon = 1e-8;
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
   * @param {Object} grads - Gradients returned by computeGradients or custom grad map.
   * @param {Function} [lossFunction] - Function to evaluate loss (returns number or scalar tensor).
   * @param {Object} [options] - Optional { maxSafeStepFn }.
   */
  applyGradients(grads, lossFunction = null, options = null) {
    this.lastStepClamped = false;
    const maxSafeStepFn = options && options.maxSafeStepFn;

    tf.tidy(() => {
      // 1. Prepare variables and gradients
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

      // 2. Update History (using previous step info)
      if (this.lastX) {
        const s = x.sub(this.lastX);
        const y = g.sub(this.lastGrad);
        const ys = y.dot(s);

        if (ys.dataSync()[0] > this.epsilon) {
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

      // 3. Compute L-BFGS Direction (d_lbfgs)
      let q = g;
      const alphas = new Array(this.history.length);

      // Backward pass
      for (let i = this.history.length - 1; i >= 0; i--) {
        const { s, y, rho } = this.history[i];
        const alpha = rho.mul(s.dot(q));
        alphas[i] = alpha;
        q = q.sub(y.mul(alpha));
      }

      // Scaling
      let r = q;
      if (this.history.length > 0) {
        const { s, y } = this.history[this.history.length - 1];
        const gamma = s.dot(y).div(y.dot(y));
        r = r.mul(gamma);
      }

      // Forward pass
      for (let i = 0; i < this.history.length; i++) {
        const { s, y, rho } = this.history[i];
        const beta = rho.mul(y.dot(r));
        r = r.add(s.mul(alphas[i].sub(beta)));
      }

      // d_lbfgs is -r (descent direction) scaled by LR
      const d_lbfgs = r.neg().mul(this.learningRate);

      // Steepest descent direction scaled by learning rate
      const d_sd = g.neg().mul(this.learningRate);

      const assignFlat = (flatTensor) => {
        let offset = 0;
        trainableVars.forEach((v) => {
          const size = v.shape.reduce((a, b) => a * b, 1);
          const newVal = flatTensor.slice([offset], [size]).reshape(v.shape);
          v.assign(newVal);
          offset += size;
        });
      };

      // If CCD filtering is active, bound the search interval [0, tUpper]
      // by checking both endpoint directions (d_lbfgs and d_sd).
      let tUpper = 1.0;
      const xArr = maxSafeStepFn && trainableVars.length === 1 ? x.dataSync() : null;
      if (xArr) {
        const resLbfgs = maxSafeStepFn(xArr, d_lbfgs.dataSync());
        if (resLbfgs.collided && resLbfgs.alphaMax < 1.0) {
          // Since step(t) scales roughly as t^2 * d_lbfgs near t=1, sqrt(alphaMax) bounds t
          tUpper = Math.min(tUpper, Math.sqrt(resLbfgs.alphaMax));
          this.lastStepClamped = true;
        }
        const resSd = maxSafeStepFn(xArr, d_sd.dataSync());
        if (resSd.collided && resSd.alphaMax < 1.0) {
          tUpper = Math.min(tUpper, resSd.alphaMax);
          this.lastStepClamped = true;
        }
      }

      // 4. Line Search for t in [0, tUpper]
      // Path: step(t) = t(1-t)*d_sd + t^2*d_lbfgs
      let bestT = tUpper;

      if (lossFunction && tUpper > 1e-12) {
        const evalAt = (t) => {
          return tf.tidy(() => {
            const t2 = t * t;
            const t1t = t * (1 - t);
            const step = d_sd.mul(t1t).add(d_lbfgs.mul(t2));
            assignFlat(x.add(step));

            const loss = lossFunction();
            return typeof loss === 'number' ? loss : loss.dataSync()[0];
          });
        };

        // Golden Section Search on [0, tUpper]
        const gr = (Math.sqrt(5) - 1) / 2;
        let a = 0;
        let b = tUpper;
        let c = b - gr * (b - a);
        let d = a + gr * (b - a);

        let fc = evalAt(c);
        let fd = evalAt(d);

        for (let i = 0; i < 10; i++) {
          if (fc < fd) {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = evalAt(c);
          } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = evalAt(d);
          }
        }
        bestT = (a + b) / 2;
      }

      // 5. Apply best step with final exact CCD verification along the chosen chord
      const t = bestT;
      const t2 = t * t;
      const t1t = t * (1 - t);
      let step = d_sd.mul(t1t).add(d_lbfgs.mul(t2));

      if (xArr) {
        const finalCheck = maxSafeStepFn(xArr, step.dataSync());
        if (finalCheck.collided && finalCheck.alphaMax < 1.0) {
          this.lastStepClamped = true;
          step = step.mul(finalCheck.alphaMax);
        }
      }

      assignFlat(x.add(step));

      // 6. Update state
      if (this.lastX) tf.dispose(this.lastX);
      if (this.lastGrad) tf.dispose(this.lastGrad);
      this.lastX = tf.keep(x);
      this.lastGrad = tf.keep(g);
    });
  }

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
