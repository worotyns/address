#!/usr/bin/env node
// npm run test-js — self-tests for the pure-JS runtime (no Python needed, uses committed generated assets).

import assert from 'node:assert/strict';
import { loadNodeExtractor } from './extract-js.mjs';

const ex = await loadNodeExtractor();

function rec(text) {
  return ex.extractRecords(text);
}

// 1. Polish footer
{
  const [r, ...rest] = rec('Acme Sp. z o.o.\nul. Marszałkowska 12/3\n00-001 Warszawa\ntel. +48 22 123 45 67, kom. 601 234 567');
  assert.equal(rest.length, 0);
  assert.equal(r.street, 'Marszałkowska');
  assert.equal(r.house, '12');
  assert.equal(r.flat, '3');
  assert.equal(r.postCode, '00-001');
  assert.equal(r.city, 'Warszawa');
  assert.equal(r.countryCode, 'PL');
  assert.equal(r.phoneNumber, '+48221234567');
  assert.deepEqual(r.phoneNumbers, ['+48221234567', '+48601234567']);
}

// 2. JSON-LD with company name — "name" must not become a person
{
  const text = '{"@context":"https://schema.org","@type":"Organization","name":"Muster GmbH",'
    + '"address":{"@type":"PostalAddress","streetAddress":"Bahnhofstraße 12","postalCode":"10115",'
    + '"addressLocality":"Berlin","addressCountry":"DE"},"telephone":"+49 30 1234567"}';
  const [r] = rec(text);
  assert.equal(r.firstName, null);
  assert.equal(r.lastName, null);
  assert.equal(r.street, 'Bahnhofstraße');
  assert.equal(r.house, '12');
  assert.equal(r.postCode, '10115');
  assert.equal(r.city, 'Berlin');
  assert.equal(r.countryCode, 'DE');
  assert.equal(r.phoneNumber, '+49301234567');
}

// 3. Negative text → no records
assert.deepEqual(rec('Zamówienie nr 2024/05/12345 z dnia 12.05.2024\nWartość: 1 234,56 zł\nNIP: 1234567890\nDziękujemy!'), []);

// 4. Split first/last name fields + local phone with country inferred from city
{
  const [r] = rec('First name: Lucas\nLast name: Weber\nStreet: Gartenweg 3\nZip code: 8001\nCity: Zürich\nCountry: Switzerland\nPhone: +41 44 123 45 67');
  assert.equal(r.firstName, 'Lucas');
  assert.equal(r.lastName, 'Weber');
  assert.equal(r.street, 'Gartenweg');
  assert.equal(r.house, '3');
  assert.equal(r.postCode, '8001');
  assert.equal(r.city, 'Zürich');
  assert.equal(r.countryCode, 'CH');
  assert.equal(r.phoneNumber, '+41441234567');
}

// 5. Tokenisation + labels sanity (pure JS tagger runs end-to-end)
{
  const text = 'Jan Kowalski, ul. Polna 5, 31-001 Kraków, tel. 601 234 567';
  const tokens = ex.tokenizeWithOffsets(text);
  const labels = ex.predictWords(text);
  assert.equal(tokens.length, labels.length);
  assert.equal(labels.filter((l) => l === 'B-FIRST_NAME').length, 1);
  assert.equal(labels.filter((l) => l === 'B-POSTCODE').length, 1);
  assert.equal(labels.filter((l) => l === 'B-CITY').length, 1);
}

// 6. Speed (warm)
{
  const text = 'Kontakt: Anna Nowak, ul. Lipowa 7, 05-500 Piaseczno, tel. 501 234 567. NIP: 525-000-00-00';
  for (let i = 0; i < 5; i++) rec(text);
  const t0 = performance.now();
  const runs = 50;
  for (let i = 0; i < runs; i++) rec(text);
  const avg = (performance.now() - t0) / runs;
  console.log(`pure-JS runtime OK — ${runs} extractions, avg ${avg.toFixed(2)} ms/text (Node ${process.version})`);
}
