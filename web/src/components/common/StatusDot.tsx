import React from 'react';

interface StatusDotProps {
  tone: 'blue' | 'green' | 'amber' | 'red' | 'muted';
  label?: string;
}

export const StatusDot: React.FC<StatusDotProps> = ({ tone, label }) => {
  return (
    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
      <span className={`status-dot dot-${tone}`} />
      {label && <span>{label}</span>}
    </span>
  );
};
