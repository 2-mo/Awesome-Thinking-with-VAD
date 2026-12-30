import { Component } from "react";
import type { ReactNode } from "react";
import { REPO } from "../atlas";

// A tab may outlive a Pages deployment and request an old, hashed chunk.
export default class LoadBoundary extends Component<{ children: ReactNode; dismiss?: () => void }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    if (!this.state.failed) return this.props.children;
    return <div role="alert" className="load-error">
      <strong>加载失败</strong>
      <button type="button" className="primary" onClick={() => location.reload()}>重新加载</button>
      <a href={REPO} target="_blank" rel="noreferrer">GitHub ↗</a>
      {this.props.dismiss && <button type="button" className="text-action" onClick={this.props.dismiss}>关闭</button>}
    </div>;
  }
}
