// The bundled JSON-Schema-subset validator (replaces the private schema library the engine
// this project descends from imported at module top level).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { validate } from '../src/json-schema.js'

test('types: each declared type is enforced, with the offending path in the message', () => {
  const s = { type: 'object', properties: { a: { type: 'string' }, b: { type: 'integer' }, c: { type: 'number' }, d: { type: 'boolean' }, e: { type: 'array' }, f: { type: 'null' } } }
  assert.deepEqual(validate(s, { a: 'x', b: 2, c: 2.5, d: false, e: [], f: null }), { a: 'x', b: 2, c: 2.5, d: false, e: [], f: null })
  assert.throws(() => validate(s, { a: 1 }), /TypeError: \$\.a: expected string, got number/)
  assert.throws(() => validate(s, { b: 1.5 }), /\$\.b: expected integer, got number/)
  assert.throws(() => validate(s, { b: NaN }), /\$\.b: expected integer, got number/, 'NaN is not a number')
  assert.throws(() => validate(s, { e: {} }), /\$\.e: expected array, got object/)
  assert.throws(() => validate(s, null), /\$: expected object, got null/)
})

test('type arrays accept any listed type', () => {
  const s = { type: ['string', 'null'] }
  assert.equal(validate(s, 'x'), 'x')
  assert.equal(validate(s, null), null)
  assert.throws(() => validate(s, 3), /expected string\|null, got number/)
})

test('defaults: filled in without mutating the input', () => {
  const s = { type: 'object', properties: { a: { type: 'integer', default: 7 }, b: { type: 'string', default: 'x' } }, required: ['a'] }
  const input = { b: 'given' }
  const out = validate(s, input)
  assert.deepEqual(out, { b: 'given', a: 7 })
  assert.deepEqual(input, { b: 'given' }, 'input untouched')
  assert.deepEqual(validate(s, undefined, '$'), undefined, 'absent optional object stays undefined')
  assert.deepEqual(validate({ type: 'object', properties: { a: { type: 'string' } } }, {}), {}, 'optional property without default is not invented')
})

test('required: a missing required property is an error naming the path', () => {
  const s = { type: 'object', properties: { a: { type: 'string' } }, required: ['a', 'z'] }
  assert.throws(() => validate(s, { a: 'x' }), /\$: missing required property "z"/)
  assert.deepEqual(validate(s, { a: 'x', z: 1 }), { a: 'x', z: 1 })
})

test('additionalProperties: false rejects unknown keys; otherwise they pass through', () => {
  const strict = { type: 'object', properties: { a: { type: 'string' } }, additionalProperties: false }
  assert.deepEqual(validate(strict, { a: 'x' }), { a: 'x' })
  assert.throws(() => validate(strict, { a: 'x', oops: 1 }), /\$: unknown property "oops"/)
  const loose = { type: 'object', properties: { a: { type: 'string' } } }
  assert.deepEqual(validate(loose, { a: 'x', extra: { deep: true } }), { a: 'x', extra: { deep: true } })
})

test('items, enum, minimum', () => {
  const s = { type: 'object', properties: { list: { type: 'array', items: { type: 'integer', minimum: 0 } }, mode: { type: 'string', enum: ['a', 'b'] }, n: { type: 'number', minimum: 1.5 } } }
  assert.deepEqual(validate(s, { list: [1, 2, 3], mode: 'a', n: 1.5 }), { list: [1, 2, 3], mode: 'a', n: 1.5 })
  assert.throws(() => validate(s, { list: [1, 'x'] }), /\$\.list\[1\]: expected integer, got string/)
  assert.throws(() => validate(s, { list: [1, -1] }), /\$\.list\[1\]: must be >= 0/)
  assert.throws(() => validate(s, { mode: 'c' }), /\$\.mode: must be one of a, b/)
  assert.throws(() => validate(s, { n: 1 }), /\$\.n: must be >= 1.5/)
  assert.equal(validate({ minimum: 1.5 }, '5'), '5', 'minimum is not applied to non-numbers (declare a type to reject them)')
})

test('nested objects and arrays of objects', () => {
  const s = { type: 'object', properties: { paths: { type: 'object', properties: { db: { type: 'string', default: 'mem.sqlite' } }, required: ['db'] }, hooks: { type: 'array', items: { type: 'object', properties: { name: { type: 'string' } }, required: ['name'] } } } }
  assert.deepEqual(validate(s, { paths: {}, hooks: [{ name: 'a' }] }), { paths: { db: 'mem.sqlite' }, hooks: [{ name: 'a' }] })
  assert.throws(() => validate(s, { hooks: [{}] }), /\$\.hooks\[0\]: missing required property "name"/)
})

test('unknown keywords are ignored (a richer host schema still passes through)', () => {
  const s = { type: 'string', $schema: 'x', pattern: '^a', format: 'email', description: 'doc' }
  assert.equal(validate(s, 'zzz'), 'zzz')
  assert.equal(validate(null, 5), 5)
  assert.equal(validate({}, 5), 5)
})
