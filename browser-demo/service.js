import { useState, useEffect } from 'react';
import meta from './meta.json';
export const isFile = location.protocol === 'file:';
const port = location.pathname.startsWith('/demos/') ? '/api/' + meta.service : '';
export const liveUrl = 'https://portfoliork-gamma.vercel.app/demos/' + meta.id + '.html';
export function useService(endpoint, params, enabled = true, delay = 0) {
  const [retry, tryAgain] = useState(0);
  const [state, store] = useState({});
  const body = JSON.stringify(params);
  const key = JSON.stringify([endpoint, body, enabled, retry]);
  useEffect(() => {
    if (!enabled || isFile) return;
    const controller = new AbortController();
    let timeout,
      disposed = false;
    const timer = setTimeout(async () => {
      timeout = setTimeout(() => controller.abort(), 20000);
      try {
        const response = await fetch(port + endpoint, {
          ...(body
            ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body }
            : {}),
          cache: 'no-store',
          signal: controller.signal,
        });
        const value = await response.json().catch(() => null);
        if (disposed) return;
        if (!response.ok || !value) {
          const detail = value?.detail;
          const hint = typeof detail === 'string' ? detail : detail?.[0]?.msg;
          store({
            key,
            error: response.status === 422 && hint ? hint : 'Service unavailable. Please retry.',
          });
        } else store({ key, data: value });
      } catch (e) {
        if (!disposed)
          store({
            key,
            error:
              e.name === 'AbortError'
                ? 'The request timed out. Please retry.'
                : 'Could not reach the service. Check your connection.',
          });
      } finally {
        clearTimeout(timeout);
      }
    }, delay);
    return () => {
      disposed = true;
      clearTimeout(timer);
      clearTimeout(timeout);
      controller.abort();
    };
  }, [key, endpoint, enabled, body, delay]);
  return {
    ...(key === state.key ? state : {}),
    pending: enabled && !isFile && key !== state.key,
    retry: () => tryAgain((n) => n + 1),
  };
}
