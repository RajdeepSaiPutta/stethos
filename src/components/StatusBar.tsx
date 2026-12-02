import type { HealthInfo } from '../lib/types'

interface StatusBarProps {
  gpuInfo: HealthInfo | null
  modelsLoaded: Record<string, boolean>
  note?: string | null
}

export function StatusBar({ gpuInfo, modelsLoaded, note }: StatusBarProps) {
  const total = Object.keys(modelsLoaded).length
  const loaded = Object.values(modelsLoaded).filter(Boolean).length
  const backendUp = gpuInfo !== null

  return (
    <footer className="h-6 px-3 flex items-center justify-between text-[10px] font-mono gap-4" style={{ borderTop: '1px solid var(--border)', background: 'var(--chrome)', color: 'var(--text-faint)' }}>
      <div className="flex items-center gap-3">
        <span className="flex items-center gap-1.5">
          <span className="w-1.5 h-1.5 rounded-full" style={{ background: backendUp ? 'var(--good)' : 'var(--warn)' }} />
          sidecar {backendUp ? 'connected' : note === 'unreachable' ? 'unreachable — retrying' : 'starting…'}
        </span>
        <span>models {loaded}/{total}</span>
      </div>
      <div className="flex items-center gap-3 min-w-0">
        <span className="truncate">
          {gpuInfo?.device && gpuInfo.device !== 'cpu'
            ? [
                gpuInfo.gpu_name ?? gpuInfo.device,
                gpuInfo.gpu_memory_total_mb
                  ? `${Math.round(gpuInfo.gpu_memory_total_mb)} MB`
                  : null,
              ]
                .filter(Boolean)
                .join(' · ')
            : 'cpu'}
        </span>
        <span className="hidden sm:inline">research use only</span>
      </div>
    </footer>
  )
}
