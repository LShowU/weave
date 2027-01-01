// host/cordis-shim.js —— OPTIONAL bundle entry for plugin hosts that load `{ name, inject, Config, apply }`.
//
// It is only ever imported by such a host (or by a test); nothing in the engine imports it, and it
// imports no host package — only the host-agnostic engine and adapter. A host without a plugin
// loader uses createMemory() directly. `Config` is a plain JSON-Schema-subset object carrying a
// validate() method (json-schema.js), so hosts that validate config can and hosts that don't need not.
import { createMemory, CONFIG_SCHEMA, resolveConfig } from '../engine.js'
import { validate } from '../json-schema.js'

export const name = 'weave-memory'
export const inject = []
export const Config = { ...CONFIG_SCHEMA, validate(value) { return validate(this, value) } }
export { resolveConfig }

/** Map the engine's hook contract onto a host that registers handlers with ctx.on(event, fn). */
function hooksOf(ctx) {
  const on = (event) => (fn) => { const off = ctx.on?.(event, fn); return () => { if (typeof off === 'function') off(); else ctx.off?.(event, fn) } }
  const hooks = {}
  if (typeof ctx.on === 'function') {
    if (typeof ctx.emit === 'function' || eventExists(ctx, 'agent/pre-step')) hooks.onPreStep = on('agent/pre-step')
    hooks.onTurnStopping = on('agent/turn-stopping')
    hooks.onRequestError = on('agent/request-error')
  }
  return hooks
}
// Hosts differ in whether they expose a way to ask which events exist; without one we register optimistically
// (a host that never dispatches an event simply never calls the handler).
function eventExists() { return false }

/**
 * @param {{ logger?: object, on?: Function, off?: Function, effect?: Function, tools?: object, get?: Function, sessionQuery?: object }} ctx
 * @param {object} [config]
 */
export function apply(ctx, config = {}) {
  if (config.enabled === false) {
    ctx.logger?.info?.('weave: 未启用（config.enabled=false），不加载模型、不注册钩子')
    return undefined
  }
  const mem = createMemory({
    logger: ctx.logger,
    hooks: hooksOf(ctx),
    tools: ctx.tools,
    sessionQuery: ctx.get?.('sessionQuery') ?? ctx.sessionQuery,
  }, config)
  // Never return the engine from apply(): plugin loaders reject non-disposer return values ("Invalid effect").
  void mem.init().then(() => { mem.start(); ctx.effect?.(() => () => mem.close()) })
    .catch((e) => ctx.logger?.warn?.('weave: 初始化失败 :: ' + String(e?.message || e)))
  return undefined
}

export default { name, inject, Config, apply }
