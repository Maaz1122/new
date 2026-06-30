/**
 * AI Email Classifier (real machine-learning models)
 *
 * Replaces the old keyword-matching filter with genuine pre-trained
 * transformer models that run locally via transformers.js
 * (@xenova/transformers). No API key and no internet are required after the
 * models are downloaded once (they are cached on disk in backend/.models).
 *
 * We use two small, pre-trained models from Hugging Face (we did NOT train
 * anything ourselves):
 *
 *   1. onnx-community/bert-finetuned-phishing-ONNX
 *      -> labels: "benign" / "phishing"
 *      -> a BERT model fine-tuned to detect phishing / scam / malicious
 *         content in emails, URLs and messages. This is our main "is this
 *         dangerous?" detector.
 *
 *   2. onnx-community/tanaos-spam-detection-v1-ONNX
 *      -> labels: "not_spam" / "spam"
 *      -> detects unsolicited spam / junk mail, used to refine the label.
 *
 * Detection is based on the MEANING of the text (the neural network), not on
 * hardcoded keyword lists. If the models cannot be loaded (e.g. no internet
 * on the very first run), we transparently fall back to the old heuristic
 * analyzer so the app keeps working.
 */

const path = require('path');
const { analyzeEmail: heuristicAnalyze, detectTone } = require('./aiAnalysis');

const PHISHING_MODEL = 'onnx-community/bert-finetuned-phishing-ONNX';
const SPAM_MODEL = 'onnx-community/tanaos-spam-detection-v1-ONNX';

// A label is trusted when the model is at least this confident (0-1).
const THREAT_THRESHOLD = 0.5;
const SUSPICIOUS_THRESHOLD = 0.35;

// Subject keywords used ONLY to highlight a safe email as "important".
// This is not a security/spam filter - harmful detection is 100% the AI model.
const importantKeywords = ['meeting', 'project', 'invoice', 'deadline', 'urgent', 'important'];

let modelsPromise = null;

/**
 * Lazily load both models the first time they are needed, then reuse them.
 * @returns {Promise<{phishing: Function, spam: Function}>}
 */
async function getModels() {
  if (!modelsPromise) {
    modelsPromise = (async () => {
      // Import the ESM-only library from CommonJS.
      const { pipeline, env } = await import('@xenova/transformers');
      // Cache downloaded models inside the backend folder so they only
      // download once and then work fully offline.
      env.cacheDir = path.join(__dirname, '..', '..', '.models');
      env.allowRemoteModels = true;
      env.allowLocalModels = true;

      console.log('[AI] Loading email threat-detection models (first run downloads them once)...');
      const [phishing, spam] = await Promise.all([
        pipeline('text-classification', PHISHING_MODEL, { quantized: true }),
        pipeline('text-classification', SPAM_MODEL, { quantized: true }),
      ]);
      console.log('[AI] Email threat-detection models ready.');
      return { phishing, spam };
    })().catch((err) => {
      // Reset so a later request can retry the download.
      modelsPromise = null;
      throw err;
    });
  }
  return modelsPromise;
}

/**
 * Pull the probability of a given label out of a transformers.js result.
 */
function scoreFor(results, label) {
  const hit = (Array.isArray(results) ? results : [results]).find((r) => r.label === label);
  return hit ? hit.score : 0;
}

/**
 * Turn the raw model probabilities into the result shape the rest of the
 * app expects.
 */
function buildResult(phishingProb, spamProb, subject, body) {
  let classification = 'inbox';
  let threatLevel = 'safe';

  // Phishing takes precedence: under-warning a real phishing email is far
  // worse than over-warning ordinary junk mail.
  if (phishingProb >= THREAT_THRESHOLD) {
    classification = 'phishing';
    threatLevel = 'phishing';
  } else if (spamProb >= THREAT_THRESHOLD) {
    classification = 'spam';
    threatLevel = 'spam';
  } else if (Math.max(phishingProb, spamProb) >= SUSPICIOUS_THRESHOLD) {
    threatLevel = 'suspicious';
  } else {
    // Safe email - optionally surface it as "important".
    const subjectLower = (subject || '').toLowerCase();
    if (importantKeywords.some((k) => subjectLower.includes(k))) {
      classification = 'important';
    }
  }

  const spamProbability = Math.round(Math.max(phishingProb, spamProb) * 100);

  let confidence;
  let details;
  if (classification === 'phishing') {
    confidence = Math.round(phishingProb * 100);
    details = `AI model detected a likely phishing / scam attempt (${confidence}% confidence). Do not click links or share passwords, codes or payment details.`;
  } else if (classification === 'spam') {
    confidence = Math.round(spamProb * 100);
    details = `AI model classified this as spam / junk mail (${confidence}% confidence).`;
  } else if (threatLevel === 'suspicious') {
    confidence = spamProbability;
    details = `AI model found some suspicious signals (${confidence}% confidence). Treat with caution.`;
  } else if (classification === 'important') {
    confidence = Math.round((1 - Math.max(phishingProb, spamProb)) * 100);
    details = 'AI model found no threats. Flagged as important based on the subject.';
  } else {
    confidence = Math.round((1 - Math.max(phishingProb, spamProb)) * 100);
    details = 'AI model found no threats. Email appears safe.';
  }

  return {
    classification,
    threatLevel,
    confidence,
    details,
    spamProbability,
    isPhishing: classification === 'phishing',
    isSpam: classification === 'spam',
    isImportant: classification === 'important',
    // Tone is a minor UI field, not a threat signal, so we keep the lightweight detector.
    tone: detectTone(subject, body),
    source: 'ai-model',
  };
}

/**
 * Analyze an email with the real AI models.
 * @param {{subject?: string, body?: string, senderEmail?: string}} emailData
 * @returns {Promise<Object>} analysis result (same fields the old analyzer returned)
 */
async function analyzeEmailAI({ subject = '', body = '', senderEmail = '' } = {}) {
  const text = `${subject}\n\n${body}`.trim();

  if (!text) {
    return buildResult(0, 0, subject, body);
  }

  try {
    const { phishing, spam } = await getModels();
    // Truncate very long emails; the model only needs the first part to
    // understand the intent, and it keeps inference fast.
    const input = text.slice(0, 2000);

    const [phishingOut, spamOut] = await Promise.all([
      phishing(input, { topk: null }),
      spam(input, { topk: null }),
    ]);

    const phishingProb = scoreFor(phishingOut, 'phishing');
    const spamProb = scoreFor(spamOut, 'spam');

    return buildResult(phishingProb, spamProb, subject, body);
  } catch (err) {
    // Network/model failure: fall back to the simple heuristic so email still sends.
    console.error('[AI] Models unavailable, falling back to heuristic analysis:', err.message);
    const fallback = heuristicAnalyze({ subject, body, senderEmail });
    return {
      ...fallback,
      classification:
        fallback.threatLevel === 'phishing' ? 'phishing'
          : fallback.threatLevel === 'spam' ? 'spam'
            : 'inbox',
      isSpam: fallback.threatLevel === 'spam',
      isImportant: false,
      source: 'heuristic-fallback',
    };
  }
}

module.exports = { analyzeEmailAI, PHISHING_MODEL, SPAM_MODEL };
