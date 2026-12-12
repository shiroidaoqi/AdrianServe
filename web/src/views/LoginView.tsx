import { useState, type FormEvent } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { LockPasswordIcon, ArrowRight02Icon } from '@hugeicons/core-free-icons'

import { api, ApiError } from '@/api/client'
import { BrandMark } from '@/components/BrandMark'
import { GlassCard } from '@/components/liquid-glass/glass-card'
import { GlassInput } from '@/components/liquid-glass/glass-input'
import { GlassActionButton } from '@/components/liquid-glass/glass-action-button'
import { GlassButton } from '@/components/liquid-glass/glass-button'
import { toast } from '@/components/liquid-glass/glass-toast'
import { useI18n } from '@/i18n'

export function LoginView({ onAuthenticated }: { onAuthenticated: () => Promise<void> | void }) {
  const { lang, toggleLang, t } = useI18n()
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async () => {
    setError(null)
    try {
      await api.login(password)
      toast.success(t.common.ready)
      await onAuthenticated()
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : t.login.error
      setError(msg || t.login.error)
      throw err
    }
  }

  const onFormSubmit = (e: FormEvent) => {
    e.preventDefault()
    void handleSubmit().catch(() => {})
  }

  return (
    <div className="relative flex min-h-screen flex-col items-center justify-center px-4 py-10">
      <div className="absolute top-5 right-5">
        <GlassButton size="sm" onClick={toggleLang}>
          {lang === 'en' ? '中文' : 'EN'}
        </GlassButton>
      </div>

      <GlassCard className="w-full max-w-[420px] p-7 sm:p-8" live>
        <div className="flex flex-col items-center text-center">
          <BrandMark size={52} className="mb-4" />
          <h1 className="text-[22px] font-semibold tracking-tight text-slate-900">
            {t.login.title}
          </h1>
          <p className="mt-1.5 text-[13.5px] leading-relaxed text-slate-600">
            {t.login.subtitle}
          </p>
        </div>

        <form onSubmit={onFormSubmit} className="mt-6 flex flex-col gap-4">
          <label className="flex flex-col gap-1.5">
            <span className="px-1 text-xs font-semibold tracking-wide text-slate-600 uppercase">
              {t.login.passwordLabel}
            </span>
            <GlassInput
              type="password"
              size="lg"
              value={password}
              onValueChange={(val) => {
                setPassword(val)
                if (error) setError(null)
              }}
              placeholder={t.login.passwordPlaceholder}
              start={<HugeiconsIcon icon={LockPasswordIcon} />}
              className="w-full"
              autoFocus
            />
          </label>

          {error && (
            <div className="rounded-2xl border border-rose-500/25 bg-rose-500/10 px-3.5 py-2.5 text-xs font-medium text-rose-700">
              {error}
            </div>
          )}

          <div className="mt-1 flex justify-end">
            <GlassActionButton
              type="button"
              material="tinted"
              size="lg"
              className="w-full bg-[#0A84FF] text-white"
              pendingLabel={t.login.submitting}
              successLabel={t.common.ready}
              errorLabel={t.login.error}
              icon={<HugeiconsIcon icon={ArrowRight02Icon} />}
              onAction={handleSubmit}
            >
              {t.login.submit}
            </GlassActionButton>
          </div>
        </form>

        <div className="mt-6 border-t border-slate-900/8 pt-4 text-center text-xs font-medium text-slate-500">
          {t.login.footer}
        </div>
      </GlassCard>
    </div>
  )
}
