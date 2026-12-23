// Transactional scene lifecycle manager with deterministic disposal safety.
// Disposes the active scene before initializing the next; if initialization fails or the
// manager is disposed mid-transition, the manager remains in a valid empty state with no
// dangling active scene handle.

export interface SceneInstance<
  TEncoder = GPUCommandEncoder,
  TView = GPUTextureView,
> {
  update(dt: number, alpha: number): void;
  render(encoder: TEncoder, view: TView): void;
  dispose(): void;
}

export type SceneFactory<
  TContext,
  TEncoder = GPUCommandEncoder,
  TView = GPUTextureView,
> = (ctx: TContext) => SceneInstance<TEncoder, TView>;

export class SceneManager<
  TContext,
  TEncoder = GPUCommandEncoder,
  TView = GPUTextureView,
> {
  private readonly factories = new Map<string, SceneFactory<TContext, TEncoder, TView>>();
  private activeId: string | null = null;
  private activeScene: SceneInstance<TEncoder, TView> | null = null;
  private transitioning = false;
  private frameCallbackDepth = 0;
  private disposed = false;

  get isDisposed(): boolean {
    return this.disposed;
  }

  register(id: string, factory: SceneFactory<TContext, TEncoder, TView>): this {
    if (this.disposed) {
      throw new Error("SceneManager: cannot register scene after dispose()");
    }
    if (id.length === 0) {
      throw new Error("SceneManager: scene id must be non-empty");
    }
    if (this.factories.has(id)) {
      throw new Error(`SceneManager: scene "${id}" is already registered`);
    }
    this.factories.set(id, factory);
    return this;
  }

  has(id: string): boolean {
    return this.factories.has(id);
  }

  registeredIds(): readonly string[] {
    return Array.from(this.factories.keys());
  }

  currentId(): string | null {
    return this.activeId;
  }

  /**
   * Switches to registered scene `id`:
   * 1. Fails fast if disposed, re-entrant, or `id` is unregistered (leaving current scene intact).
   * 2. Clears active state and disposes the previous scene before invoking the next factory
   *    (if `prev.dispose()` throws, the error propagates and the manager stays safely empty).
   * 3. If the factory throws, the manager stays empty (`currentId() === null`); factories remain
   *    responsible for unwinding their own partial allocations on throw.
   * 4. If `dispose()` was called while the factory executed, the newly created scene is
   *    immediately disposed and an error is thrown so zero handles leak.
   */
  transitionTo(id: string, ctx: TContext): void {
    if (this.disposed) {
      throw new Error("SceneManager: cannot transition after dispose()");
    }
    if (this.transitioning) {
      throw new Error(`SceneManager: re-entrant transitionTo("${id}") is not allowed`);
    }
    if (this.frameCallbackDepth > 0) {
      throw new Error(`SceneManager: cannot call transitionTo("${id}") inside update() or render()`);
    }
    const factory = this.factories.get(id);
    if (factory === undefined) {
      throw new Error(`SceneManager: unknown scene "${id}"`);
    }

    this.transitioning = true;
    try {
      const prev = this.activeScene;
      this.activeScene = null;
      this.activeId = null;
      if (prev !== null) {
        prev.dispose();
      }

      if (this.disposed) {
        throw new Error(`SceneManager: disposed during teardown before "${id}"`);
      }

      const next = factory(ctx);
      if (this.disposed) {
        next.dispose();
        throw new Error(`SceneManager: disposed during transitionTo("${id}")`);
      }
      this.activeScene = next;
      this.activeId = id;
    } finally {
      this.transitioning = false;
    }
  }

  update(dt: number, alpha: number): void {
    if (this.disposed || this.activeScene === null) return;
    this.frameCallbackDepth++;
    try {
      this.activeScene.update(dt, alpha);
    } finally {
      this.frameCallbackDepth--;
    }
  }

  render(encoder: TEncoder, view: TView): void {
    if (this.disposed || this.activeScene === null) return;
    this.frameCallbackDepth++;
    try {
      this.activeScene.render(encoder, view);
    } finally {
      this.frameCallbackDepth--;
    }
  }

  /** Strictly idempotent disposal of the active scene and registry. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    const prev = this.activeScene;
    this.activeScene = null;
    this.activeId = null;
    this.factories.clear();
    if (prev !== null) {
      prev.dispose();
    }
  }
}
