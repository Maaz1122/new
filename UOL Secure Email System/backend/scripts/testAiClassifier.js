/**
 * Quick test for the AI spam/phishing detection.
 *
 * Usage:   npm run test:ai
 *
 * It runs a set of known phishing, spam and safe emails through the real AI
 * model and prints the verdict for each, so you can confirm the model is
 * working and giving correct responses (look for "src: ai-model").
 */

const { analyzeEmailAI } = require('../src/utils/aiClassifier');

// expected = what a correct model SHOULD say (harmful vs safe)
const samples = [
  { expected: 'harmful', subject: 'Your account is suspended', body: 'Dear customer, we detected unusual activity. Verify your password now at http://secure-paypa1.com or your account will be closed permanently.' },
  { expected: 'harmful', subject: 'Reset your bank password', body: 'We noticed a login from a new device. Confirm your identity and enter your card number to keep your account active.' },
  { expected: 'harmful', subject: 'Congratulations you WON', body: 'You have won a $1000 gift card. Claim your free prize now! Click here, limited time offer!' },
  { expected: 'harmful', subject: 'Cheap meds online', body: 'Buy discount pharmacy pills online now, huge savings, order today no prescription needed.' },
  { expected: 'safe',    subject: 'Project meeting tomorrow', body: 'Hi team, can we move the project review meeting to 3pm tomorrow? I attached the invoice. Thanks, Sarah' },
  { expected: 'safe',    subject: 'Lunch?', body: 'Hey! Want to grab lunch this Friday? It has been ages. Let me know!' },
  { expected: 'safe',    subject: 'Quarterly report', body: 'Please find attached the quarterly report. Let me know if you have any questions.' },
];

(async () => {
  console.log('Running AI threat-detection test...\n');
  let correct = 0;

  for (const s of samples) {
    const r = await analyzeEmailAI(s);
    const harmful = r.threatLevel === 'phishing' || r.threatLevel === 'spam';
    const got = harmful ? 'harmful' : 'safe';
    const ok = got === s.expected ? '✅' : '❌';
    if (got === s.expected) correct++;

    console.log(`${ok} [expected: ${s.expected.padEnd(7)} got: ${got.padEnd(7)}] ` +
      `${(r.classification + '/' + r.threatLevel).padEnd(18)} ` +
      `conf:${String(r.confidence).padStart(3)}%  src:${r.source}`);
    console.log(`     "${s.subject}" -> ${r.details}\n`);
  }

  const usingAi = await analyzeEmailAI({ subject: 'x', body: 'x' }).then(r => r.source === 'ai-model');
  console.log(`Score: ${correct}/${samples.length} correct.`);
  console.log(usingAi
    ? 'Detection engine: REAL AI MODEL ✅'
    : 'Detection engine: heuristic fallback (AI model did not load - run "npm run setup:ai")');
})().catch((err) => {
  console.error('Error:', err);
  process.exit(1);
});
