// json-schema.js —— a hand-written validator for the small subset of JSON Schema
// that Weave's configuration uses. Zero dependencies.
//
// The engine this project descends from validated its plugin config with a
// private schema library loaded at module top level, which made the whole
// module fail to import without that package. Everything the config needs is
// covered by: type (with type arrays), properties / required /
// additionalProperties, items, enum, minimum, and default. Unknown keywords
// are ignored, so a richer host schema still passes through this validator.
//
// validate() returns a *new* value with defaults filled in; it never mutates
// the input. A violation throws a TypeError whose message carries the path.

const TYPES = {
  object: (v) => v !== null && typeof v === 'object' && !Array.isArray(v),
  array: (v) => Array.isArray(v),
  string: (v) => typeof v === 'string',
  boolean: (v) => typeof v === 'boolean',
  number: (v) => typeof v === 'number' && Number.isFinite(v),
  integer: (v) => Number.isInteger(v),
  null: (v) => v === null,
}

function typeOk(type, v) {
  const list = Array.isArray(type) ? type : [type]
  return list.some((t) => TYPES[t]?.(v) === true)
}

/**
 * @param {object} schema
 * @param {unknown} value
 * @param {string} [at]  JSON path for error messages
 * @returns {unknown} value with defaults applied
 */
export function validate(schema, value, at = '$') {
  if (!schema || typeof schema !== 'object') return value
  if (value === undefined) {
    if ('default' in schema) value = schema.default
    else if (schema.type && !typeOk(schema.type, undefined)) return undefined   // absent optional property
  }
  if (value === undefined) return undefined
  if (schema.type && !typeOk(schema.type, value)) {
    const got = value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value
    throw new TypeError(`${at}: expected ${[].concat(schema.type).join('|')}, got ${got}`)
  }
  if (schema.enum && !schema.enum.includes(value)) throw new TypeError(`${at}: must be one of ${schema.enum.join(', ')}`)
  if (schema.minimum !== undefined && typeof value === 'number' && value < schema.minimum) throw new TypeError(`${at}: must be >= ${schema.minimum}`)
  if (Array.isArray(value) && schema.items) value = value.map((v, i) => validate(schema.items, v, `${at}[${i}]`))
  if (TYPES.object(value)) {
    const props = schema.properties || {}
    const out = {}
    for (const [k, v] of Object.entries(value)) {
      if (k in props) out[k] = validate(props[k], v, `${at}.${k}`)
      else if (schema.additionalProperties === false) throw new TypeError(`${at}: unknown property "${k}"`)
      else out[k] = v
    }
    for (const [k, sub] of Object.entries(props)) {
      if (k in out) continue
      const filled = validate(sub, undefined, `${at}.${k}`)
      if (filled !== undefined) out[k] = filled
    }
    for (const k of schema.required || []) if (!(k in out)) throw new TypeError(`${at}: missing required property "${k}"`)
    return out
  }
  return value
}
