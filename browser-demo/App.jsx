import { useState } from 'react';
import {
  Search,
  ArrowUpRight,
  LibraryBig,
  MonitorCheck,
  ClipboardList,
  Globe2,
} from 'lucide-react';
import tests from './data.json';
export const brand = 'SHL Finder',
  Logo = LibraryBig;
export default function App() {
  const [q, type] = useState('Python'),
    [remote, filter] = useState(false);
  const words = q.toLowerCase().split(/[ ,]+/).filter(Boolean);
  const hits = tests
    .map((d) => ({ ...d, score: words.filter((w) => d.name.toLowerCase().includes(w)).length }))
    .filter((d) => (!words.length || d.score) && (!remote || d.remote))
    .sort((a, b) => b.score - a.score);
  return (
    <>
      <section className="discovery">
        <div className="eyebrow">SHL assessment catalog</div>
        <h1>Find an assessment</h1>
        <p>Search {tests.length} saved assessments by name or skill.</p>
        <div className="search flex">
          <Search />
          <input
            type="search"
            id="query"
            placeholder="Try Python, SQL or Excel"
            aria-label="Assessment search"
            value={q}
            onChange={(e) => type(e.target.value)}
          />
          <select
            aria-label="Delivery method"
            id="mode"
            value={+remote}
            onChange={(e) => filter(e.target.value === '1')}
          >
            <option value="0">All assessments</option>
            <option value="1">Remote only</option>
          </select>
        </div>
        <div className="suggest flex">
          Try{' '}
          {['SQL', 'Java', 'Excel', 'Leadership'].map((k) => (
            <button key={k} onClick={() => type(k)}>
              {k}
            </button>
          ))}
          <button
            onClick={() => {
              type('');
              filter(false);
            }}
          >
            Show all
          </button>
        </div>
      </section>
      <section className="list">
        <div className="between">
          <h2 aria-live="polite">
            {hits.length} {hits.length === 1 ? 'match' : 'matches'}
          </h2>
          <small>Keyword search · Catalog snapshot</small>
        </div>
        {hits.slice(0, 10).map((d) => (
          <a key={d.url} className="entry" href={d.url} target="_blank" rel="noopener noreferrer">
            <div className="doc">
              <ClipboardList />
            </div>
            <div>
              <h3>{d.name}</h3>
              <p>{d.kind?.slice(0, 3).join(' · ') || 'Assessment'}</p>
            </div>
            <span className="tag">
              {d.remote ? <MonitorCheck size={15} /> : <Globe2 size={15} />}
              {d.remote ? 'Remote' : 'On site'}
            </span>
            <div className="out">
              <span>View on SHL</span>
              <ArrowUpRight size={17} />
            </div>
          </a>
        ))}
        {!hits.length && (
          <div className="empty">
            <Search />
            <h3>No matching assessments</h3>
            <p>Try a shorter keyword or change the delivery method.</p>
          </div>
        )}
        {hits.length > 10 && (
          <small>Showing the first 10 matches. Add keywords to narrow the list.</small>
        )}
      </section>
    </>
  );
}
