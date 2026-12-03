import { useEffect, useState, useCallback } from 'react'
import { invoke } from '@tauri-apps/api/core'
import {
  RefreshCw, XCircle, Package, HardDrive, Cpu,
} from 'lucide-react'
import { health as sidecarHealth, models as sidecarModels, insideTauri } from '../lib/sidecar'
import { modalityValidation } from '../lib/provenance'
import type { PluginInfo, HealthInfo } from '../lib/types'

export function ModelManager() {
  const [health, setHealth] = useState<HealthInfo | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    setRefreshing(true)
    setError(null)
    try {
      // The desktop shell asks the sidecar through its own bridge; the
      // browser preview asks the same sidecar over the loopback. Without
      // the second path the panel of the models was **broken** in the
      // preview and said so with a health check that failed.
      const [h, m] = insideTauri()
        ? await Promise.all([
            invoke<HealthInfo>('python_health_check'),
            invoke<{ plugins: PluginInfo[] }>('list_models'),
          ])
        : await Promise.all([sidecarHealth(), sidecarModels()])
      setHealth({ ...h, plugins: m?.plugins ?? [] })
    } catch (e) {
      setError(typeof e === 'string' ? e : JSON.stringify(e))
    } finally {
      setRefreshing(false)
    }
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  const plugins: PluginInfo[] = health?.plugins ?? []
  const loadedCount = plugins.filter((p) => p.loaded).length

  return (
    <div className="space-y-6 animate-fade-in max-w-4xl">
      <div className="panel">
        <div className="panel-header">
          <div className="flex items-center gap-3">
            
            <h3 className="panel-title">Installed Models</h3>
          </div>
          <div className="flex items-center gap-3">
            <span className="badge badge-neutral">{loadedCount}/{plugins.length} loaded</span>
            <button onClick={refresh} disabled={refreshing} className="btn-ghost p-2" aria-label="Refresh model status">
              <RefreshCw className={`w-4 h-4 ${refreshing ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </div>

        <div>
          {error && (
            <div className="px-5 py-3 flex items-center gap-2 bg-red-500/5 text-red-400 text-sm">
              <XCircle className="w-4 h-4" />
              Health check failed: {error}
            </div>
          )}

          {plugins.map((p) => (
            <div key={p.name} className="px-3.5 py-3 flex items-center justify-between table-row-hover transition-colors gap-3">
              <div className="flex items-center gap-3 min-w-0">
                <Package className="w-3.5 h-3.5 text-[var(--text-faint)] flex-shrink-0" strokeWidth={1.6} />
                <div className="min-w-0">
                  <p className="text-sm font-medium text-white">{p.name}</p>
                  <p className="text-xs text-gray-500">{p.description || 'Inference plugin'}</p>
                  {/* A plugin that loads is a plugin that runs; it is
                      not a model that was validated.  The validation of
                      every model is in its card, and the card says
                      plainly when there is none. */}
                  <p className="text-[10.5px] text-[var(--text-faint)] mt-0.5">
                    {modalityValidation(p.name)}
                  </p>
                </div>
              </div>
              {p.loaded ? (
                <span className="badge badge-success flex-shrink-0">loaded</span>
              ) : (
                <span className="badge flex-shrink-0">load on demand</span>
              )}
            </div>
          ))}

          {plugins.length === 0 && !refreshing && (
            <p className="px-5 py-6 text-sm text-gray-500">
              No plugins reported. The python sidecar may still be starting up — hit refresh.
            </p>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="card">
          <div className="flex items-center gap-3 mb-3">
            <Cpu className="w-4 h-4 text-[var(--text-faint)]" strokeWidth={1.6} />
            <p className="text-[11px] uppercase tracking-wider text-[var(--text-faint)]">Runtime</p>
          </div>
          <dl className="space-y-2 text-sm">
            <div className="flex justify-between"><dt className="text-gray-500">Version</dt><dd className="text-gray-200">{health?.version ?? '—'}</dd></div>
            <div className="flex justify-between"><dt className="text-gray-500">Device</dt><dd className="text-gray-200">{health?.device ?? 'cpu'}{health?.gpu_name ? ` · ${health.gpu_name}` : ''}</dd></div>
            <div className="flex justify-between"><dt className="text-gray-500">CUDA</dt><dd className="text-gray-200">{health?.cuda_available ? 'available' : 'not available'}</dd></div>
            <div className="flex justify-between"><dt className="text-gray-500">ROCm</dt><dd className="text-gray-200">{health?.rocm_available ? 'available' : 'not available'}</dd></div>
            {!!health?.gpu_memory_total_mb && (
              <div className="flex justify-between"><dt className="text-gray-500">VRAM</dt><dd className="text-gray-200">{health.gpu_memory_total_mb} MB</dd></div>
            )}
          </dl>
        </div>

        <div className="card">
        <div className="flex items-center gap-3 mb-3">
          <HardDrive className="w-4 h-4 text-[var(--text-faint)]" strokeWidth={1.6} />
          <p className="text-[11px] uppercase tracking-wider text-[var(--text-faint)]">Plugin Notes</p>
        </div>
        <ul className="space-y-1.5 text-sm text-gray-400">
          <li>• Plugins load on demand — first inference in a modality is slower.</li>
          <li>• The plugin code lives under <span className="font-mono text-xs text-gray-500">python/plugins</span>; the shipped weights under <span className="font-mono text-xs text-gray-500">python/models</span>.</li>
          <li>• No data leaves this machine; inference runs in the local sidecar.</li>
          <li>
            • A loaded plugin is a plugin that <em>runs</em>. The data each
            model was trained on, its measured performance and its limitations
            are in the card of the model — <span className="font-mono text-xs text-gray-500">MODEL_CARDS.md</span> —
            three of the models carry no clinical validation and the fusion head was never trained.
          </li>
        </ul>
      </div>
      </div>
    </div>
  )
}
