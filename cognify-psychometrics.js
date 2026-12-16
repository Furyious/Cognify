/* Cognify psychometric engine.
 * Implements marginal maximum-likelihood-compatible response probability
 * and expected-a-posteriori (EAP) ability estimation for calibrated items.
 * This module intentionally does not convert theta to an IQ score: that
 * requires external population norms and validation.
 */
(function (global) {
  'use strict';

  const VERSION = 'cognify-irt-eap-v1';
  const D = 1.7;

  function validateItem(item) {
    if (!item || !Number.isFinite(Number(item.a)) || Number(item.a) <= 0 ||
        !Number.isFinite(Number(item.b)) ||
        !Number.isFinite(Number(item.c)) || Number(item.c) < 0 || Number(item.c) >= 1) {
      throw new TypeError('A calibrated item requires a > 0, finite b, and 0 <= c < 1.');
    }
  }

  function responseProbability(theta, item) {
    validateItem(item);
    if (!Number.isFinite(Number(theta))) throw new TypeError('Theta must be finite.');
    const logistic = 1 / (1 + Math.exp(-D * Number(item.a) * (Number(theta) - Number(item.b))));
    return Number(item.c) + (1 - Number(item.c)) * logistic;
  }

  function itemInformation(theta, item) {
    const p = responseProbability(theta, item);
    const a = D * Number(item.a);
    const c = Number(item.c);
    const logistic = (p - c) / (1 - c);
    const derivative = (1 - c) * a * logistic * (1 - logistic);
    return (derivative * derivative) / Math.max(1e-12, p * (1 - p));
  }

  function estimateEap(responses, options) {
    if (!Array.isArray(responses) || responses.length === 0) {
      throw new TypeError('At least one scored response is required.');
    }
    const opts = options || {};
    const min = Number.isFinite(opts.minTheta) ? opts.minTheta : -4;
    const max = Number.isFinite(opts.maxTheta) ? opts.maxTheta : 4;
    const step = Number.isFinite(opts.step) && opts.step > 0 ? opts.step : 0.01;
    if (!(max > min) || step > max - min) throw new RangeError('Invalid theta integration range.');

    responses.forEach((r) => {
      if (!r || typeof r.correct !== 'boolean') throw new TypeError('Each response needs a boolean correct value.');
      validateItem(r.item);
    });

    let weightedTheta = 0;
    let totalWeight = 0;
    let weightedThetaSquared = 0;
    const points = Math.ceil((max - min) / step);

    for (let i = 0; i <= points; i += 1) {
      const theta = Math.min(max, min + i * step);
      let logWeight = -0.5 * theta * theta; // N(0,1) prior; replace only with validated norming evidence.
      for (const response of responses) {
        const p = Math.min(1 - 1e-12, Math.max(1e-12, responseProbability(theta, response.item)));
        logWeight += response.correct ? Math.log(p) : Math.log1p(-p);
      }
      const weight = Math.exp(logWeight);
      totalWeight += weight;
      weightedTheta += theta * weight;
      weightedThetaSquared += theta * theta * weight;
    }

    if (!Number.isFinite(totalWeight) || totalWeight <= 0) {
      throw new Error('Unable to normalize the posterior distribution.');
    }
    const theta = weightedTheta / totalWeight;
    const variance = Math.max(0, weightedThetaSquared / totalWeight - theta * theta);
    return Object.freeze({
      model: VERSION,
      theta,
      standardError: Math.sqrt(variance),
      responseCount: responses.length,
      scale: 'latent_theta_not_IQ'
    });
  }

  function selfTest() {
    const easy = { a: 1, b: -1, c: 0.25 };
    const hard = { a: 1, b: 1, c: 0.25 };
    const pEasy = responseProbability(0, easy);
    const pHard = responseProbability(0, hard);
    const low = estimateEap([{ item: easy, correct: false }, { item: hard, correct: false }]);
    const high = estimateEap([{ item: easy, correct: true }, { item: hard, correct: true }]);
    return {
      probabilityOrdering: pEasy > pHard,
      monotonicAbility: high.theta > low.theta,
      finiteUncertainty: Number.isFinite(high.standardError) && high.standardError > 0
    };
  }

  global.CognifyPsychometrics = Object.freeze({
    version: VERSION,
    responseProbability,
    itemInformation,
    estimateEap,
    selfTest
  });
})(window);
