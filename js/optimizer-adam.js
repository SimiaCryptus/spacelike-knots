/**
 * Wrapper for TensorFlow.js Adam optimizer with optional crossing-free CCD step clamping.
 * Assumes 'tf' is available globally (e.g. via CDN).
 */
export class OptimizerAdam {
  constructor(learningRate) {
    this.learningRate = learningRate;
    this.optimizer = tf.train.adam(learningRate);
    this.lastStepClamped = false;
  }

  /**
   * Computes gradients for the given loss function.
   * @param {Function} lossFunction - Function that returns a scalar tensor.
   */
  computeGradients(lossFunction) {
    return this.optimizer.computeGradients(lossFunction);
  }

  /**
   * Applies gradients to variables, optionally clamping the displacement with a
   * crossing-free CCD filter `options.maxSafeStepFn(xArr, dxArr)`.
   *
   * @param {Object} grads - Gradients returned by computeGradients or custom grad map.
   * @param {Function} [_lossFunction] - Unused by Adam.
   * @param {Object} [options] - Optional { maxSafeStepFn }.
   */
  applyGradients(grads, _lossFunction = null, options = null) {
    this.lastStepClamped = false;
    const maxSafeStepFn = options && options.maxSafeStepFn;

    if (!maxSafeStepFn) {
      this.optimizer.applyGradients(grads);
      return;
    }

    const varNames = Object.keys(grads).sort();
    const allVars = tf.engine().state.registeredVariables;
    const targetVars = varNames.map((n) => allVars[n]).filter(Boolean);
    if (targetVars.length !== 1) {
      this.optimizer.applyGradients(grads);
      return;
    }

    const v = targetVars[0];
    const xPrev = new Float64Array(v.dataSync());

    // Let Adam compute its adaptive moment update in-place
    this.optimizer.applyGradients(grads);

    const xProposed = v.dataSync();
    const dx = new Float64Array(xPrev.length);
    for (let i = 0; i < xPrev.length; i++) {
      dx[i] = xProposed[i] - xPrev[i];
    }

    const { alphaMax, collided } = maxSafeStepFn(xPrev, dx);
    if (collided && alphaMax < 1.0) {
      this.lastStepClamped = true;
      const xClamped = new Float32Array(xPrev.length);
      for (let i = 0; i < xPrev.length; i++) {
        xClamped[i] = xPrev[i] + alphaMax * dx[i];
      }
      tf.tidy(() => {
        v.assign(tf.tensor(xClamped, v.shape));
      });
    }
  }

  /**
   * Updates the learning rate and disposes the prior TF.js optimizer instance.
   * @param {number} lr
   */
  setLearningRate(lr) {
    this.learningRate = lr;
    if (this.optimizer && typeof this.optimizer.dispose === 'function') {
      this.optimizer.dispose();
    }
    this.optimizer = tf.train.adam(lr);
  }
}
