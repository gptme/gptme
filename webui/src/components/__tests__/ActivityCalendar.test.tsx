import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { TooltipProvider } from '@/components/ui/tooltip';
import { ActivityCalendar } from '../ActivityCalendar';

function renderCalendar(startDate?: Date, endDate = new Date(2027, 0, 3)) {
  const onDayClick = jest.fn();
  const activityData = new Map([
    ['2026-12-31', 100],
    ['2027-01-01', 1],
  ]);
  const { container } = render(
    <TooltipProvider>
      <ActivityCalendar
        activityData={activityData}
        startDate={startDate}
        endDate={endDate}
        weeks={2}
        onDayClick={onDayClick}
      />
    </TooltipProvider>
  );
  const days = container.querySelector('svg')!.querySelectorAll('rect');
  return { days, onDayClick };
}

describe('ActivityCalendar', () => {
  it('keeps the previous year out of the first week and the color scale', () => {
    const { days, onDayClick } = renderCalendar(new Date(2027, 0, 1));
    expect(days).toHaveLength(3);
    expect(screen.queryByText('Dec')).not.toBeInTheDocument();
    expect(screen.getByText('Jan')).toBeInTheDocument();

    // Friday and Saturday share a column. Sunday starts the next one.
    expect(days.item(0).getAttribute('x')).toEqual(days.item(1).getAttribute('x'));
    expect(days.item(1).getAttribute('x')).not.toEqual(days.item(2).getAttribute('x'));
    const top = Number(days.item(2).getAttribute('y'));
    const step = Number(days.item(1).getAttribute('y')) - Number(days.item(0).getAttribute('y'));
    expect(Number(days.item(0).getAttribute('y'))).toBe(top + 5 * step);
    expect(days.item(0)).toHaveClass('fill-emerald-700');
    fireEvent.click(days.item(0));
    expect(onDayClick).toHaveBeenCalledWith('2027-01-01');
  });

  it('leaves room for the month name in a partial week', () => {
    const { days } = renderCalendar(new Date(2025, 7, 1), new Date(2025, 7, 2));
    const label = screen.getByText('Aug');
    const width = Number(label.closest('svg')?.getAttribute('width'));
    const cellWidth = Number(days.item(0).getAttribute('width'));
    expect(width - Number(label.getAttribute('x'))).toBeGreaterThanOrEqual(2 * cellWidth);
  });

  it('still starts a rolling range on Sunday', () => {
    const { days, onDayClick } = renderCalendar();
    expect(days).toHaveLength(8);
    fireEvent.click(days.item(0));
    expect(onDayClick).toHaveBeenCalledWith('2026-12-27');
  });
});
