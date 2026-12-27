import React from 'react';
import { Handle, Position, type Node, type NodeProps } from '@xyflow/react';
import { changeTagLabel, nodeTypeLabel } from '../../utils/format';

export interface KgNodeRenderData extends Record<string, unknown> {
  id: string;
  title: string;
  nodeType?: string;
  summary?: string;
  coveredCount: number;
  totalFacts: number;
  mentionCount: number;
  sourceRef?: string;
  visualState: 'seed' | 'neighbor' | 'dropped' | 'normal';
  changeState?: 'gap' | 'override' | 'final' | null;
  ordered?: boolean;
  isFocused: boolean;
  dimmed: boolean;
  scoreLabel?: string;
}

export type KgFlowNode = Node<KgNodeRenderData, 'kgNode'>;

const HANDLE_STYLE: React.CSSProperties = {
  width: 6,
  height: 6,
  background: 'rgba(255, 255, 255, 0.16)',
  border: 'none',
  opacity: 0.65,
};

export const GraphNodeCard: React.FC<NodeProps<KgFlowNode>> = ({ data }) => {
  const changeClass =
    data.changeState === 'gap'
      ? 'change-gap'
      : data.changeState === 'override'
        ? 'change-override'
        : data.changeState === 'final'
          ? 'change-final'
          : '';

  const stateClass =
    data.visualState === 'seed'
      ? 'state-seed'
      : data.visualState === 'neighbor'
        ? 'state-neighbor'
        : data.visualState === 'dropped'
          ? 'state-dropped'
          : '';

  const typeDisplay = nodeTypeLabel(data.nodeType);

  const retrievalText =
    data.visualState === 'seed'
      ? 'Seed'
      : data.visualState === 'neighbor'
        ? '1-hop chọn'
        : data.visualState === 'dropped'
          ? 'Rớt < 0.32'
          : '';

  const changeText = data.changeState ? changeTagLabel(data.changeState) : '';

  const topColor =
    data.changeState === 'gap'
      ? 'var(--amber)'
      : data.changeState === 'override'
        ? 'var(--blue)'
        : data.changeState === 'final'
          ? 'var(--green)'
          : data.visualState === 'seed'
            ? 'var(--blue)'
            : data.visualState === 'neighbor'
              ? 'var(--green)'
              : data.visualState === 'dropped'
                ? 'var(--amber)'
                : 'var(--text-muted)';

  const topLabel = changeText
    ? retrievalText
      ? `${changeText} · ${retrievalText}`
      : changeText
    : retrievalText || typeDisplay;

  return (
    <div
      className={`kg-node ${stateClass} ${changeClass} ${data.isFocused ? 'state-selected' : ''} ${data.dimmed ? 'dimmed' : ''}`}
      data-node-id={data.id}
      data-change-state={data.changeState || 'none'}
    >
      {/* 4-side directional handles so edges always enter/exit cleanly without looping under nodes */}
      <Handle id="top-t" type="target" position={Position.Top} style={HANDLE_STYLE} />
      <Handle id="top-s" type="source" position={Position.Top} style={HANDLE_STYLE} />
      <Handle id="right-t" type="target" position={Position.Right} style={HANDLE_STYLE} />
      <Handle id="right-s" type="source" position={Position.Right} style={HANDLE_STYLE} />
      <Handle id="bottom-t" type="target" position={Position.Bottom} style={HANDLE_STYLE} />
      <Handle id="bottom-s" type="source" position={Position.Bottom} style={HANDLE_STYLE} />
      <Handle id="left-t" type="target" position={Position.Left} style={HANDLE_STYLE} />
      <Handle id="left-s" type="source" position={Position.Left} style={HANDLE_STYLE} />

      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          fontSize: 10.5,
          color: topColor,
          fontWeight: 500,
          marginBottom: 4,
          gap: 6,
        }}
      >
        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {topLabel}
        </span>
        {data.scoreLabel && <span className="mono">{data.scoreLabel}</span>}
      </div>

      <div
        style={{
          fontSize: 12.5,
          fontWeight: 600,
          color: 'var(--text-primary)',
          lineHeight: 1.35,
          marginBottom: 4,
        }}
      >
        {data.title}
      </div>

      {(changeText || retrievalText) && (
        <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 4 }}>
          {typeDisplay}
          {data.ordered ? ' · có thứ tự' : ''}
        </div>
      )}

      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          fontSize: 11,
          color: 'var(--text-secondary)',
        }}
      >
        <span>
          Đã nói:{' '}
          <strong className={data.coveredCount > 0 ? 'text-green mono' : 'mono text-primary'}>
            {data.coveredCount}/{data.totalFacts}
          </strong>
        </span>
        <span className="mono">Nhắc: {data.mentionCount}</span>
      </div>

      {data.sourceRef && (
        <div
          className="text-muted mono"
          style={{
            fontSize: 10.5,
            marginTop: 4,
            whiteSpace: 'nowrap',
            overflow: 'hidden',
            textOverflow: 'ellipsis',
          }}
        >
          {data.sourceRef}
        </div>
      )}
    </div>
  );
};
