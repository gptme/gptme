import { render, screen } from '@testing-library/react';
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
