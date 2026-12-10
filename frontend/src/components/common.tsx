import type { ReactNode } from "react";
import { Button, InlineLoading } from "@carbon/react";
import { Renew, WarningAlt } from "@carbon/icons-react";
import type { ApiError } from "../lib/api";
import { useI18n } from "../lib/i18n";

export function Loading({ label }: { label?: string }) {
  const { t } = useI18n();
  return (
    <div className="state">
      <InlineLoading description={label ?? t("common.loading")} />
    </div>
  );
}

export function ErrorBlock({ error, onRetry }: { error: ApiError | null; onRetry?: () => void }) {
  const { t } = useI18n();
  return (
    <div className="state" role="alert">
      <span className="row">
        <WarningAlt size={20} style={{ fill: "var(--cds-support-error)" }} />
        <strong>{t("common.error")}</strong>
      </span>
      <span className="muted">{error?.status === 0 ? t("common.network") : error?.message}</span>
      {onRetry && (
        <Button kind="tertiary" size="sm" renderIcon={Renew} onClick={onRetry}>
          {t("common.retry")}
        </Button>
      )}
    </div>
  );
}

export function SectionHead({ eyebrow, title, icon }: { eyebrow: string; title: string; lead?: string; icon?: ReactNode }) {
  return (
    <header>
      <p className="section-eyebrow">
        {icon}
        {eyebrow}
      </p>
      <h2 className="section-title">{title}</h2>
    </header>
  );
}

export function Panel({ title, sub, children }: { title: string; sub?: string; children: ReactNode }) {
  return (
    <div className="panel">
      <h4>{title}</h4>
      {sub ? <p className="panel-sub">{sub}</p> : <div style={{ height: "1rem" }} />}
      {children}
    </div>
  );
}

export function Kpi({ label, value, hint, tone }: { label: string; value: string; hint?: string; tone?: "accent" }) {
  return (
    <div className={`kpi${tone ? " " + tone : ""}`}>
      <span className="kpi-label">{label}</span>
      <span className="kpi-value">{value}</span>
      {hint && <span className="kpi-hint">{hint}</span>}
    </div>
  );
}
