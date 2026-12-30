import { getApiErrorPresentation } from '../api';

// The server's text, from gptme/llm/credential_errors.py. Without this title a
// refused message has no inline error and no Retry.
it.each([
  'my-llm rejected the API key (401: bad token).\nThe key comes from MY_LLM_API_KEY in your gptme config.',
  'gemini rejected the API key (400: Please pass a valid API key).',
  'Error: gptme rejected the sign-in (401: expired).',
])('shows a rejected key or sign-in as an authentication failure: %s', (message) => {
  expect(getApiErrorPresentation(message)).toEqual({
    title: 'Authentication failed',
    description: message,
  });
});
