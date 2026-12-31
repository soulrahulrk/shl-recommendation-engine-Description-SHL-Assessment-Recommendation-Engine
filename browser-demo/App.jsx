import { useState } from 'react';
import {
  Search,
  ArrowUpRight,
  LibraryBig,
  MonitorCheck,
  ClipboardList,
  Globe2,
  ArrowRight,
  Clock3,
} from 'lucide-react';
import tests from './data.json';
import { useService, isFile, liveUrl } from './service';
export const brand = 'SHL Finder',
  Logo = LibraryBig;
const examples = [
  ['Python & SQL', 'A data analyst who uses Python, SQL and Excel'],
  ['Java', 'Java developer with Spring and JavaScript skills'],
  ['Leadership', 'Leadership, coaching and communication for a team manager'],
];
const types = [...new Set(tests.flatMap((t) => t.kind))].filter(Boolean).sort();
const catalog = tests.map((d) => ({
  ...d,
  test_type: d.kind,
  remote_support: d.remote ? 'Yes' : 'No',
  duration: Math.max(0, ...(String(d.duration).match(/\d+/g) || []).map(Number)) || null,
}));
export default function App() {
  const [q, type] = useState(isFile ? '' : examples[0][1]);
  const [duration, time] = useState(''),
    [kind, filter] = useState('');
  const [submitted, submit] = useState(isFile ? null : examples[0][1]);
  const [llm, enable] = useState(false);
  const [page, more] = useState(1);
  const browse = submitted === null;
  const query = q.trim();
  const changed = !browse && submitted !== query;
  const listing = useService('/assessments?limit=500', undefined, browse);
  const rows =
    listing.data?.assessments?.map((d) => ({
      name: d.test_name,
      url: d.url,
      description: d.description,
      remote_support: d.remote_testing,
      test_type: d.test_types,
      duration: Math.max(0, ...(String(d.duration).match(/\d+/g) || []).map(Number)) || null,
    })) ?? catalog;
  const result = useService(
    '/recommend',
    {
      query: submitted,
      use_llm: llm,
      max_duration: Number(duration) || null,
      test_type: kind || null,
    },
    !browse && !changed
  );
  const words = query
    .toLowerCase()
    .split(/[\s,]+/)
    .filter(Boolean);
  const local = browse
    ? rows.filter(
        (d) =>
          (!kind || d.test_type.includes(kind)) &&
          (!duration || (d.duration && d.duration <= Number(duration))) &&
          words.every((w) => d.name.toLowerCase().includes(w))
      )
    : [];
  const hits = browse ? local.slice(0, page * 10) : result.data?.recommended_assessments || [];
  function search(text) {
    type(text);
    submit(text.trim() || null);
    more(1);
  }
  function all() {
    enable(false);
    search('');
    time('');
    filter('');
  }
  return (
    <>
      <section className="discovery">
        <div className="eyebrow">SHL assessment catalog</div>
        <h1>{browse ? 'Browse the catalog' : 'Find an assessment'}</h1>
        <p>
          {browse
            ? 'Search ' + catalog.length + ' saved assessments by name.'
            : 'Describe a role or paste job requirements to rank the best matches.'}
        </p>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (!isFile && query) search(q);
          }}
        >
          <div className="search flex">
            <Search size={21} />
            <textarea
              rows={2}
              id="query"
              maxLength={5000}
              placeholder={browse ? 'Search by assessment name' : 'Add job requirements or skills'}
              aria-label="Job requirements or skills"
              value={q}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && !isFile) {
                  e.preventDefault();
                  e.currentTarget.form.requestSubmit();
                }
              }}
              onChange={(e) => {
                type(e.target.value);
                more(1);
              }}
            />
            {!isFile && (
              <button type="submit" className="btn" disabled={!query}>
                Find matches <ArrowRight size={18} />
              </button>
            )}
          </div>
          <div className="filters flex">
            <label>
              <Clock3 size={16} />
              <select
                aria-label="Maximum assessment duration"
                value={duration}
                onChange={(e) => {
                  time(e.target.value);
                  more(1);
                }}
              >
                <option value="">Any duration</option>
                {[15, 30, 45, 60, 90].map((n) => (
                  <option value={n} key={n}>
                    Up to {n} min
                  </option>
                ))}
              </select>
            </label>
            <label>
              <ClipboardList size={16} />
              <select
                aria-label="Assessment type"
                value={kind}
                onChange={(e) => {
                  filter(e.target.value);
                  more(1);
                }}
              >
                <option value="">All test types</option>
                {types.map((x) => (
                  <option key={x}>{x}</option>
                ))}
              </select>
            </label>
            {!isFile && (
              <button type="button" onClick={all}>
                Browse catalog
              </button>
            )}
          </div>
          {!isFile && !browse && (
            <div className="model-control">
              <label>
                <input
                  id="llm"
                  type="checkbox"
                  checked={llm}
                  onChange={(e) => enable(e.target.checked)}
                />{' '}
                AI reranking
              </label>
              <span>Optional · Sends job text to NVIDIA via Vercel. Omit personal details.</span>
            </div>
          )}
        </form>
        {!isFile && (
          <div className="suggest flex">
            Try{' '}
            {examples.map(([label, text]) => (
              <button key={label} onClick={() => search(text)}>
                {label}
              </button>
            ))}
          </div>
        )}
      </section>
      <section className="list" aria-live="polite" aria-busy={result.pending}>
        <div className="between">
          <h2>
            {changed
              ? 'Search ready'
              : result.pending
                ? 'Ranking assessments…'
                : result.error
                  ? 'Search interrupted'
                  : browse
                    ? local.length + ' assessments'
                    : 'Recommended assessments'}
          </h2>
          <small>
            {browse
              ? 'Saved catalog · Name search'
              : result.data
                ? (result.data.llm_status === 'applied' ? 'Nemotron reranked · ' : '') +
                  (result.data.retrieval === 'hybrid'
                    ? 'MiniLM + keyword search'
                    : 'Keyword search') +
                  (result.data.max_duration != null
                    ? ' · ≤ ' + result.data.max_duration + ' min'
                    : '')
                : '377 assessments'}
          </small>
        </div>
        {isFile && (
          <p>
            Offline catalog ·{' '}
            <a className="action" href={liveUrl}>
              Open live recommendations ↗
            </a>
          </p>
        )}
        {!browse &&
          !changed &&
          llm &&
          result.data &&
          !['applied', 'not_needed'].includes(result.data.llm_status) && (
            <div className="fallback" role="status">
              AI reranking unavailable. Showing the original search results.{' '}
              <button className="action" onClick={result.retry}>
                Retry AI
              </button>
            </div>
          )}
        {changed && (
          <p>
            {query
              ? 'Select Find matches or press Enter to search.'
              : 'Enter a role or browse the catalog.'}
          </p>
        )}
        {result.error && (
          <div role="alert" className="empty">
            {result.error}
            <button className="btn" onClick={result.retry}>
              Retry search
            </button>
            <button className="action" onClick={all}>
              Browse saved catalog
            </button>
          </div>
        )}
        {hits.length > 0 && (
          <small className="source-note">
            December 2025 catalog · Some SHL links now open a broader product page.
          </small>
        )}
        {!browse && hits.length > 0 && (
          <div className="export-line">
            <button
              className="action"
              onClick={() => {
                const blob = new Blob([JSON.stringify(result.data, null, 2)], {
                  type: 'application/json',
                });
                const el = document.createElement('a');
                el.href = URL.createObjectURL(blob);
                el.download = 'assessment-shortlist.json';
                el.click();
                setTimeout(() => URL.revokeObjectURL(el.href), 5000);
              }}
            >
              Export shortlist ↓
            </button>
          </div>
        )}
        {hits.map((d, i) => (
          <article key={d.url} className="entry">
            <div className="doc">
              {browse ? <ClipboardList size={21} /> : String(i + 1).padStart(2, '0')}
            </div>
            <div>
              <h3>{d.name}</h3>
              <p>
                {d.test_type?.slice(0, 3).join(' · ') || 'Assessment'}
                {d.duration ? ' · ' + d.duration + ' min' : ''}
              </p>
              {d.description &&
                (d.description.length > 175 ? (
                  <details>
                    <summary>Assessment details</summary>
                    <p>{d.description}</p>
                  </details>
                ) : (
                  <p>{d.description}</p>
                ))}
            </div>
            <span className="tag">
              {d.remote_support === 'Yes' ? (
                <>
                  <MonitorCheck size={15} /> Remote
                </>
              ) : (
                <>
                  <Globe2 size={15} /> On site
                </>
              )}
            </span>
            <a
              className="out"
              href={d.url}
              target="_blank"
              rel="noopener noreferrer"
              aria-label={'SHL site for ' + d.name}
            >
              <span>SHL site</span>
              <ArrowUpRight size={17} />
            </a>
          </article>
        ))}
        {!hits.length && !result.pending && !result.error && !changed && (
          <div className="empty">
            <Search />
            <h3>No matching assessments</h3>
            <p>Try a different skill or loosen your filters.</p>
            <button className="action" onClick={all}>
              Clear filters and browse all
            </button>
          </div>
        )}
        {browse && local.length > hits.length && (
          <button className="btn" onClick={() => more((p) => p + 1)}>
            Show more · {hits.length} of {local.length}
          </button>
        )}
      </section>
    </>
  );
}
