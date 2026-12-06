(() => {
  'use strict';

  const wordInput = document.getElementById('rule-helper-word');
  const ruleInput = document.getElementById('rule-helper-rule');
  const resultOutput = document.getElementById('rule-helper-result');
  const statusOutput = document.getElementById('rule-helper-status');
  const applyButton = document.getElementById('rule-helper-apply');
  if (!wordInput || !ruleInput || !resultOutput || !statusOutput || !applyButton) return;

  let csrfToken = '';
  let csrfPromise = null;
  let debounceTimer = null;
  let requestController = null;
  let requestSequence = 0;

  function setStatus(message, isError = false) {
    statusOutput.textContent = message;
    statusOutput.dataset.state = isError ? 'error' : 'ready';
  }

  async function getCsrfToken() {
    if (csrfToken) return csrfToken;
    if (!csrfPromise) {
      csrfPromise = fetch('/api/auth/me', { cache: 'no-store', credentials: 'same-origin' })
        .then(async (response) => {
          const data = await response.json();
          if (!response.ok || !data.authenticated || !data.csrf_token) {
            throw new Error('Your RULEOPS session has expired. Sign in again.');
          }
          csrfToken = data.csrf_token;
          return csrfToken;
        })
        .finally(() => { csrfPromise = null; });
    }
    return csrfPromise;
  }

  async function applyRule() {
    const requestId = ++requestSequence;
    const word = wordInput.value;
    const rule = ruleInput.value;
    if (!word.length) {
      resultOutput.textContent = 'Enter a word to preview the transformation.';
      setStatus('Waiting for Word Input.');
      return;
    }
    if (!rule.length) {
      resultOutput.textContent = word;
      setStatus('Empty rule: identity transformation.');
      return;
    }
    const ruleBytes = new TextEncoder().encode(rule).length;
    if (ruleBytes > 255) {
      resultOutput.textContent = 'No result';
      setStatus(`Rule input is ${ruleBytes} UTF-8 bytes; maximum is 255 bytes (31 Hashcat operations).`, true);
      return;
    }

    if (requestController) requestController.abort();
    requestController = new AbortController();
    applyButton.disabled = true;
    setStatus('Applying rule…');
    try {
      const token = await getCsrfToken();
      const response = await fetch('/api/rule-helper/apply', {
        method: 'POST',
        credentials: 'same-origin',
        cache: 'no-store',
        signal: requestController.signal,
        headers: {
          'Content-Type': 'application/json',
          'X-CSRF-Token': token,
        },
        body: JSON.stringify({ word, rule }),
      });
      const data = await response.json();
      if (requestId !== requestSequence) return;
      if (response.status === 401) {
        if (typeof window.handleUnauthorizedResponse === 'function') {
          await window.handleUnauthorizedResponse();
        } else {
          setStatus('Your session could not be verified. Reload or sign in manually when ready.', true);
        }
        return;
      }
      if (!response.ok) throw new Error(data.error || 'Rule could not be applied.');
      resultOutput.textContent = data.result;
      const count = Number(data.operation_count || 0);
      setStatus(`${count} operation${count === 1 ? '' : 's'} applied · CPU reference interpreter`);
    } catch (error) {
      if (error.name === 'AbortError' || requestId !== requestSequence) return;
      resultOutput.textContent = 'No result';
      setStatus(error.message || 'Rule preview failed.', true);
    } finally {
      if (requestId === requestSequence) applyButton.disabled = false;
    }
  }

  function scheduleApply() {
    window.clearTimeout(debounceTimer);
    debounceTimer = window.setTimeout(applyRule, 180);
  }

  wordInput.addEventListener('input', scheduleApply);
  ruleInput.addEventListener('input', scheduleApply);
  applyButton.addEventListener('click', applyRule);
  applyRule();
})();
