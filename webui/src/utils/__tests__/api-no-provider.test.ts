import {
  ApiClientError,
  NO_PROVIDER_ERROR_DESCRIPTION,
  getApiErrorPresentation,
  isProviderRefusalTitle,
} from '../api';

describe('server without an LLM provider', () => {
  const serverError = 'No model specified and no default model set';
  const expected = {
    title: 'Provider not configured',
    description: NO_PROVIDER_ERROR_DESCRIPTION,
  };

  it.each([
    ['HTTP 400', new ApiClientError(serverError, 400)],
    ['Error', new Error(serverError)],
    ['string', serverError],
    ['saved system row', `Error: ${serverError}`],
  ] as const)('classifies the %s the server answers with', (_source, error) => {
    expect(getApiErrorPresentation(error)).toEqual(expected);
    expect(
      getApiErrorPresentation(error, {
        fallbackTitle: 'Generation failed',
        fallbackDescription: '',
      })
    ).toEqual(expected);
  });

  it('is a refusal the user acts on, like payment and authentication failures', () => {
    expect(isProviderRefusalTitle(expected.title)).toBe(true);
    expect(isProviderRefusalTitle('Payment required')).toBe(true);
    expect(isProviderRefusalTitle('Authentication failed')).toBe(true);
    expect(isProviderRefusalTitle('Generation failed')).toBe(false);
    expect(isProviderRefusalTitle('Error')).toBe(false);
  });

  it('leaves other 400s and text that merely mentions the phrase alone', () => {
    for (const message of [
      'Model "foo/bar" is not routable',
      'Log said: No model specified and no default model set',
    ]) {
      expect(getApiErrorPresentation(new ApiClientError(message, 400)).title).toBe('Error');
    }
  });

  it('keeps an authentication refusal as authentication', () => {
    expect(getApiErrorPresentation(new ApiClientError(serverError, 401)).title).toBe(
      'Authentication failed'
    );
  });
});
