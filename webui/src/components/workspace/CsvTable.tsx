const MAX_ROWS = 300;

/** Split CSV into rows of cells; quoted cells may hold separators, quotes and line breaks. */
export function parseCsv(text: string, separator: string, maxRows = Infinity): string[][] {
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
    } else if (c === '\n') {
      rows.push([...row, cell]);
      row = [];
      cell = '';
    } else if (c !== '\r') {
      cell += c;
    }
  }
  if ((cell !== '' || row.length) && rows.length < maxRows) rows.push([...row, cell]);
  return rows;
}

/** Excel writes `;` where the comma is the decimal sign. */
function detectSeparator(text: string): string {
  const header = text.slice(0, text.indexOf('\n') + 1 || text.length);
  return header.split(';').length > header.split(',').length ? ';' : ',';
}

export function CsvTable({
  content,
  separator,
  truncated,
}: {
  content: string;
  separator?: string;
  truncated?: boolean;
}) {
  const text = content.replace(/^\uFEFF/, '');
  // One row past the limit tells whether something is left out.
  const rows = parseCsv(text, separator ?? detectSeparator(text), MAX_ROWS + 2);
  const [header = [], ...body] = rows;
  return (
    <div className="min-h-0 flex-1 overflow-auto">
      <table className="w-full border-collapse text-sm">
        <thead className="sticky top-0 bg-muted">
          <tr>
            {header.map((cell, i) => (
              <th key={i} className="border px-2 py-1 text-left font-medium">
                {cell}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {body.slice(0, MAX_ROWS).map((row, r) => (
            <tr key={r}>
              {row.map((cell, i) => (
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
          Only the first {Math.min(body.length, MAX_ROWS)} rows are shown. Download the file to see
          all of it.
        </p>
      )}
    </div>
  );
}
