import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { Folder } from 'lucide-react';
import { TooltipProvider } from '@/components/ui/tooltip';
import { NavigationIcons } from '../NavigationIcons';

const items = ['One', 'Two', 'Three'].map((label) => ({ id: label, label, icon: Folder }));
const button = (name: string) => screen.getByRole('button', { name });

it('is one Tab stop, with the arrow keys moving inside it', async () => {
  const onTabSelect = jest.fn();
  const user = userEvent.setup();
  render(
    <TooltipProvider>
      <NavigationIcons navItems={items} activeTab="Two" onTabSelect={onTabSelect} />
      <button>after</button>
    </TooltipProvider>
  );
  await user.tab();
  expect(button('Two')).toHaveFocus();
  await user.keyboard('{ArrowDown}');
  expect(button('Three')).toHaveFocus();
  await user.keyboard('{ArrowDown}');
  expect(button('One')).toHaveFocus();
  await user.keyboard('{End}{Enter}');
  expect(onTabSelect).toHaveBeenCalledWith('Three');
  await user.tab();
  expect(button('after')).toHaveFocus();
  await user.tab({ shift: true });
  expect(button('Three')).toHaveFocus();
});
