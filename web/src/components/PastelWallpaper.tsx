export function PastelWallpaper() {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 -z-10 overflow-hidden bg-[#F5F7FC]"
    >
      {/* Continuous Apple Light Silk pastel gradient canvas */}
      <div
        className="absolute inset-0"
        style={{
          background:
            'radial-gradient(120% 90% at 12% 8%, rgba(186, 226, 255, 0.78) 0%, rgba(186, 226, 255, 0) 58%), ' +
            'radial-gradient(100% 85% at 88% 12%, rgba(212, 206, 255, 0.72) 0%, rgba(212, 206, 255, 0) 56%), ' +
            'radial-gradient(95% 85% at 78% 88%, rgba(188, 244, 228, 0.62) 0%, rgba(188, 244, 228, 0) 55%), ' +
            'radial-gradient(90% 80% at 18% 85%, rgba(255, 223, 210, 0.56) 0%, rgba(255, 223, 210, 0) 56%), ' +
            'linear-gradient(160deg, #F8FAFF 0%, #EEF4FC 52%, #F6F7FB 100%)',
        }}
      />

      {/* Luminous silk ribbons & soft refractive orbs for WebGL2 liquid-glass bending */}
      <div
        className="as-blob-slow absolute -top-24 left-[8%] h-[420px] w-[520px] rounded-full opacity-70 blur-3xl"
        style={{
          background:
            'radial-gradient(circle at 40% 40%, rgba(96, 165, 250, 0.36), rgba(147, 197, 253, 0.14) 55%, transparent 75%)',
        }}
      />
      <div
        className="as-blob-slower absolute top-[18%] -right-20 h-[440px] w-[480px] rounded-full opacity-65 blur-3xl"
        style={{
          background:
            'radial-gradient(circle at 50% 45%, rgba(167, 139, 250, 0.30), rgba(196, 181, 253, 0.12) 55%, transparent 75%)',
        }}
      />
      <div
        className="as-blob-slow absolute -bottom-24 left-[28%] h-[400px] w-[560px] rounded-full opacity-60 blur-3xl"
        style={{
          background:
            'radial-gradient(circle at 50% 50%, rgba(94, 234, 212, 0.28), rgba(167, 243, 208, 0.10) 58%, transparent 78%)',
        }}
      />

      {/* Subtle architectural horizon sheen */}
      <div
        className="absolute inset-x-0 top-0 h-44 opacity-70"
        style={{
          background:
            'linear-gradient(180deg, rgba(255, 255, 255, 0.65) 0%, rgba(255, 255, 255, 0) 100%)',
        }}
      />
    </div>
  )
}
