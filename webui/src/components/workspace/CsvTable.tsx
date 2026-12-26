import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { PreviewTabs } from '@/components/PreviewTabs';

const MAX_ROWS = 300;
const MAX_COLUMNS = 50;

/** Split CSV into rows of cells; quoted cells may hold separators, quotes and line breaks. */
function readCsv(
  text: string,
  separator: string,
  maxRows: number
): { rows: string[][]; endedInRow: boolean } {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = '';
  let quoted = false;
  for (let i = 0; i < text.length && rows.length < maxRows; i++) {
    const c = text[i];
    if (quoted) {
      if (c !== '"') cell += c;
      else if (text[i + 1] === '"') cell += text[++i];
      else quoted = false;
    } else if (c === '"' && cell === '') {
      quoted = true;
    } else if (c === separator) {
      row.push(cell);
      cell = '';
    } else if (c === '\n' || (c === '\r' && text[i + 1] !== '\n')) {
      // A lone \r ends a row too ("CSV (Macintosh)").
      rows.push([...row, cell]);
      row = [];
      cell = '';
    } else if (c !== '\r') {
      cell += c;
    }
  }
  // The text ended inside a row, not after its line break.
  const endedInRow = (cell !== '' || row.length > 0) && rows.length < maxRows;
  if (endedInRow) rows.push([...row, cell]);
  return { rows, endedInRow };
}

export function parseCsv(text: string, separator: string, maxRows = Infinity): string[][] {
  return readCsv(text, separator, maxRows).rows;
}

/** Excel writes `;` where the comma is the decimal sign. */
function detectSeparator(text: string): string {
  // Count the cells of the first row, so separators inside quotes don't count.
  const cells = (separator: string) => parseCsv(text, separator, 1)[0]?.length ?? 0;
  return cells(';') > cells(',') ? ';' : ',';
}

export function CsvTable({
  content,
  separator,
  truncated,
  onShowMore,
}: {
  content: string;
  separator?: string;
  truncated?: boolean;
  /** Loads a longer start of the file. */
  onShowMore?: () => void;
}) {
  const [asText, setAsText] = useState(false);
  const text = content.replace(/^\uFEFF/, '');
  // One row past the limit tells whether something is left out.
  const { rows, endedInRow } = readCsv(text, separator ?? detectSeparator(text), MAX_ROWS + 2);
  // A cut text may end inside a row, which then holds half a number. A row that
  // ends in its line break is whole.
  if (truncated && endedInRow && rows.length > 1) rows.pop();
  const [header = [], ...body] = rows;
  const columnsLeftOut = rows.some((row) => row.length > MAX_COLUMNS);
  const toggle = (
    <Button variant="ghost" size="sm" className="self-end" onClick={() => setAsText(!asText)}>
      {asText ? 'Show as table' : 'Show as text'}
    </Button>
  );
  if (asText) {
    return (
      <div className="flex min-h-0 flex-1 flex-col overflow-auto">
        {toggle}
        <PreviewTabs
          variant="panel"
          content={content}
          language="plaintext"
          truncated={truncated}
          onShowMore={onShowMore}
        />
      </div>
    );
  }
  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-auto">
      {toggle}
      <table className="w-full border-collapse text-sm">
        <thead className="sticky top-0 bg-muted">
          <tr>
            {header.slice(0, MAX_COLUMNS).map((cell, i) => (
              <th key={i} className="border px-2 py-1 text-left font-medium">
                {cell}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {body.slice(0, MAX_ROWS).map((row, r) => (
            <tr key={r}>
              {row.slice(0, MAX_COLUMNS).map((cell, i) => (
                <td key={i} className="border px-2 py-1">
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {(body.length > MAX_ROWS || truncated) && (
        <p className="p-2 text-xs text-muted-foreground">
          Only the first {Math.min(body.length, MAX_ROWS)} rows are shown.{' '}
          {truncated && body.length <= MAX_ROWS && onShowMore ? (
            <button type="button" className="font-medium underline" onClick={onShowMore}>
              Show more
            </button>
          ) : (
            'Download the file to see all of it.'
          )}
        </p>
      )}
      {columnsLeftOut && (
        <p className="p-2 text-xs text-muted-foreground">
          Only the first {MAX_COLUMNS} columns are shown.
        </p>
      )}
    </div>
  );
}
