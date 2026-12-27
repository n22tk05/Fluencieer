import React from 'react';
import { RotateCcw } from 'lucide-react';

interface ErrorBoundaryProps {
  resetKey?: string | number;
  viewName?: string;
  children: React.ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
  componentStack: string;
}

export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = {
      hasError: false,
      errorMessage: '',
      componentStack: '',
    };
  }

  static getDerivedStateFromError(error: Error): Partial<ErrorBoundaryState> {
    return {
      hasError: true,
      errorMessage: error?.message || String(error) || 'Lỗi không xác định khi hiển thị giao diện',
    };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    this.setState({
      errorMessage: error?.message || String(error),
      componentStack: info.componentStack || '',
    });
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false, errorMessage: '', componentStack: '' });
    }
  }

  handleReset = () => {
    this.setState({ hasError: false, errorMessage: '', componentStack: '' });
  };

  render() {
    if (this.state.hasError) {
      return (
        <section className="bento-card" style={{ flex: 1 }} role="alert">
          <div className="bento-card-header">
            <div className="bento-card-title text-red">
              Sự cố hiển thị tại khung nhìn {this.props.viewName || 'Inspector'}
            </div>
            <button type="button" className="btn btn-sm" onClick={this.handleReset}>
              <RotateCcw size={12} />
              <span>Thử tải lại khung nhìn</span>
            </button>
          </div>
          <div className="bento-card-body">
            <div className="flat-section">
              <div className="text-secondary" style={{ marginBottom: 8 }}>
                Khung nhìn gặp ngoại lệ dữ liệu runtime và đã được cô lập an toàn để không làm trắng màn hình.
              </div>
              <pre className="code-block text-red">{this.state.errorMessage}</pre>
            </div>
            {this.state.componentStack && (
              <div className="flat-section">
                <div className="flat-section-title">
                  <span>Ngăn xếp thành phần (Component Stack)</span>
                </div>
                <pre className="code-block text-secondary" style={{ maxHeight: 240, overflow: 'auto' }}>
                  {this.state.componentStack.trim()}
                </pre>
              </div>
            )}
          </div>
        </section>
      );
    }

    return this.props.children;
  }
}
