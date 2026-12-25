import { fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { CsvTable, parseCsv } from '../workspace/CsvTable';

test('keeps separators, quotes and line breaks inside quoted cells', () => {
  expect(parseCsv('a,b\r\n"1,5","say ""hi""\nthere"\n', ',')).toEqual([
    ['a', 'b'],
    ['1,5', 'say "hi"\nthere'],
  ]);
});

test('shows a budget as a table, also with semicolons', () => {
  render(<CsvTable content={'\uFEFFItem;Cost\nRent;1,50\n'} />);
  expect(screen.getByRole('columnheader', { name: 'Item' })).toBeInTheDocument();
  expect(screen.getByRole('cell', { name: '1,50' })).toBeInTheDocument();
  expect(screen.queryByText(/Only the first/)).not.toBeInTheDocument();
});

test('says when rows are left out', () => {
  render(<CsvTable content={'n\n' + '1\n'.repeat(400)} />);
  expect(screen.getAllByRole('row')).toHaveLength(301);
  expect(screen.getByText(/Only the first 300 rows/)).toBeInTheDocument();
});

test('leaves out the last row of a cut text, which may hold half a number', () => {
  render(<CsvTable content={'Item,Cost\nRent,900\nCar,12'} truncated />);
  expect(screen.getByRole('cell', { name: '900' })).toBeInTheDocument();
  expect(screen.queryByRole('cell', { name: '12' })).not.toBeInTheDocument();
  expect(screen.getByText(/Only the first 1 rows/)).toBeInTheDocument();
});

test('keeps the last row of a cut text when it ends in its line break', () => {
  render(<CsvTable content={'Item,Cost\nRent,900\nCar,12\n'} truncated />);
  expect(screen.getByRole('cell', { name: '900' })).toBeInTheDocument();
  expect(screen.getByRole('cell', { name: '12' })).toBeInTheDocument();
});

test('shows 300 whole rows of a cut text when the cut falls after the 300th line break', () => {
  render(<CsvTable content={'n\n' + '1\n'.repeat(300)} truncated />);
  expect(screen.getAllByRole('row')).toHaveLength(301);
});

test('reads Mac line endings and ignores separators inside quoted headers', () => {
  expect(parseCsv('a,b\r1,2\r', ',')).toEqual([
    ['a', 'b'],
    ['1', '2'],
  ]);
  render(<CsvTable content={'"Label; notes; extra",Value\nx,1\n'} />);
  expect(screen.getAllByRole('columnheader')).toHaveLength(2);
});

test('limits columns and still offers the text', () => {
  render(<CsvTable content={'a,'.repeat(80) + 'z\n'} />);
  expect(screen.getAllByRole('columnheader')).toHaveLength(50);
  expect(screen.getByText(/first 50 columns/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Show as text' }));
  expect(screen.queryByRole('table')).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Show as table' })).toBeInTheDocument();
});
