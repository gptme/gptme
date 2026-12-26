import { isCommandMessage } from '../useTurnFileChanges';

// Same cases as tests/test_coming_from_other_agents.py and tests/test_message_command.py.
test.each([
  ['/help', true],
  ['/home/me/a.py', false],
  ['!ls', true],
  ['! git status', true],
  ['!', false],
  ['!   ', false],
  ['!!', false],
  ['![shot](a.png) what is wrong here?', false],
  ['hello!', false],
])('isCommandMessage(%j) is %s', (content, expected) => {
  expect(isCommandMessage(content)).toBe(expected);
});
