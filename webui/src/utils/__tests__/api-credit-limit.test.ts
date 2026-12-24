import { ApiClientError, getApiErrorPresentation } from '../api';

describe('provider credit-limit dumps', () => {
  const previousErrors = Array.from({ length: 5 }, (_, index) => ({
    code: 402,
    message:
      'This request requires more credits, or fewer max_tokens. ' +
      'You requested up to 65536 tokens, but can only afford ' +
      `${9 + index}. To increase, visit https://openrouter.ai/settings/credits`,
  }));
  const creditDump =
    'Error code: 402 - ' +
    JSON.stringify({
      message:
        'This request requires more credits, or fewer max_tokens. ' +
        'You requested up to 65536 tokens, but can only afford 9. ' +
        'To increase, visit https://openrouter.ai/settings/credits',
      code: 402,
      metadata: { provider_name: null, previous_errors: previousErrors },
    });
  const description =
    'Provider credit limit reached. Select another available model or provider, or replenish the provider balance.';

  it('collapses a nested provider credit-limit dump and keeps raw diagnostics', () => {
    const result = getApiErrorPresentation(creditDump);

    expect(result.title).toBe('Payment required');
    expect(result.description).toBe(description);
    expect(result.description).not.toContain('previous_errors');
    expect(result.details).toBe(creditDump);
  });

  it.each([
    ['string', (message: string) => message],
    ['Error', (message: string) => new Error(message)],
    ['ApiClientError', (message: string) => new ApiClientError(message, 500)],
  ] as const)('collapses the same credit-limit dump from an SSE %s', (_source, wrap) => {
    expect(getApiErrorPresentation(wrap(creditDump))).toEqual({
      title: 'Payment required',
      description,
      details: creditDump,
    });
  });

  it('leaves plain diagnostic text that merely mentions credits untouched', () => {
    for (const message of [
      'Error: insufficient credits/project does not exist',
      'The log mentioned payment required yesterday',
      'Error: workspace /projects/previous_errors does not exist',
      '{"error": {"message": "Cannot read /projects/402: config"}}',
      '{"error": {"message": "Cannot read /projects/previous_errors"}}',
    ]) {
      expect(getApiErrorPresentation(message)).toEqual({
        title: 'Error',
        description: message,
      });
    }
  });
});
