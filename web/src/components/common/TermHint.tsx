import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { GLOSSARY } from '../../data/glossary';

interface TermHintProps {
  term: string;
  label?: string;
  title?: string;
  explanation?: string;
  icon?: '!' | 'i';
}

export const TermHint: React.FC<TermHintProps> = ({
  term,
  label,
  title,
  explanation,
  icon = 'i',
}) => {
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{ top: number; left: number; placeBelow: boolean }>({
    top: 0,
    left: 0,
    placeBelow: false,
  });
  const btnRef = useRef<HTMLButtonElement | null>(null);

  const entry = GLOSSARY[term];
  const tooltipTitle = title || entry?.title || term;
  const tooltipBody =
    explanation ||
    entry?.description ||
    `Thuật ngữ kỹ thuật "${term}" trong hệ thống Fluencieer.`;

  const updatePosition = useCallback(() => {
    const el = btnRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const tooltipWidth = 310;
    const placeBelow = rect.top < 140;
    let left = rect.left + rect.width / 2 - tooltipWidth / 2;
    left = Math.max(10, Math.min(window.innerWidth - tooltipWidth - 10, left));
    const top = placeBelow ? rect.bottom + 7 : rect.top - 7;
    setCoords({ top, left, placeBelow });
  }, []);

  const handleOpen = () => {
    updatePosition();
    setOpen(true);
  };

  const handleClose = () => {
    setOpen(false);
  };

  useEffect(() => {
    if (!open) return;
    const onScrollOrResize = () => updatePosition();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('scroll', onScrollOrResize, true);
    window.addEventListener('resize', onScrollOrResize);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('scroll', onScrollOrResize, true);
      window.removeEventListener('resize', onScrollOrResize);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [open, updatePosition]);

  return (
    <span className="term-hint-wrap">
      {label !== undefined && <span>{label}</span>}
      <button
        ref={btnRef}
        type="button"
        className="term-hint-btn"
        aria-label={`Giải thích ${term}`}
        data-term-hint={term}
        onMouseEnter={handleOpen}
        onMouseLeave={handleClose}
        onFocus={handleOpen}
        onBlur={handleClose}
        onClick={(e) => {
          e.stopPropagation();
          if (open) handleClose();
          else handleOpen();
        }}
      >
        {icon === '!' ? '!' : 'i'}
      </button>
      {open &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            role="tooltip"
            className="term-tooltip-portal"
            style={{
              left: `${coords.left}px`,
              top: `${coords.top}px`,
              transform: coords.placeBelow ? 'none' : 'translateY(-100%)',
            }}
          >
            <div className="term-tooltip-title">{tooltipTitle}</div>
            <div className="term-tooltip-body">{tooltipBody}</div>
          </div>,
          document.body,
        )}
    </span>
  );
};
