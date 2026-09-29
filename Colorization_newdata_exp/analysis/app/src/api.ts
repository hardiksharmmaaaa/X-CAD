export type Mask = { id: string; source_id: string; width: number; height: number; bounds: number[] };
export type Asset = { id: string; name: string; width: number; height: number; role: string; mask?: Mask; device?: string; revision?: number };
export type Job = { id: string; state: string; error: string | null; result: Asset | null };
export type Placement = { x: number; y: number; scale: number; rotation: number };
export type Settings = { transform: Placement; mode: 'xray' | 'overlay'; strength: number; softness: number };
export const url = (id: string, file = 'preview.png') => `/api/assets/${id}/${file}`;

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Request failed (${res.status}). Check the file or settings and try again.`);
  }
  return res.json();
}
export const post = <T,>(path: string, body: unknown) => request<T>(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
export async function waitJob(job: Job, progress: (state: string) => void): Promise<Asset> {
  const started = Date.now();
  while (job.state === 'queued' || job.state === 'running') {
    progress(job.state);
    if (Date.now() - started > 180000) throw new Error('Processing is taking longer than expected. Your uploads are kept; try again shortly.');
    await new Promise(resolve => setTimeout(resolve, 650));
    job = await request<Job>(`/jobs/${job.id}`);
  }
  if (job.state !== 'succeeded' || !job.result) throw new Error(job.error || 'Processing failed. Try again.');
  return job.result;
}
