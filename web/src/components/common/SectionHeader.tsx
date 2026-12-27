import React from 'react';
import { TermHint } from './TermHint';

interface SectionHeaderProps {
  title: string;
  termHint?: string;
  meta?: React.ReactNode;
  actions?: React.ReactNode;
}

export const SectionHeader: React.FC<SectionHeaderProps> = ({
  title,
  termHint,
  meta,
  actions,
}) => {
  return (
    <div className="bento-card-header">
      <div className="bento-card-title">
        <span>{title}</span>
        {termHint && <TermHint term={termHint} />}
      </div>
      <div className="bento-card-meta">
        {meta}
        {actions}
      </div>
    </div>
  );
};
