// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract MedRecon {

    struct ReconRecord {
        address submitter;
        bytes32 originalHash;
        bytes32 step1Hash;
        bytes32 step2Hash;
        bytes32 step3Hash;
        string modelVersion;
        uint256 timestamp;
    }

    mapping(uint256 => ReconRecord) public records;
    uint256 public recordCount;

    event RecordCreated(
        uint256 indexed recordId,
        address indexed submitter,
        bytes32 originalHash,
        string modelVersion,
        uint256 timestamp
    );

    function createRecord(
        bytes32 originalHash,
        bytes32 step1Hash,
        bytes32 step2Hash,
        bytes32 step3Hash,
        string memory modelVersion
    ) public returns (uint256) {
        uint256 recordId = recordCount++;
        records[recordId] = ReconRecord({
            submitter: msg.sender,
            originalHash: originalHash,
            step1Hash: step1Hash,
            step2Hash: step2Hash,
            step3Hash: step3Hash,
            modelVersion: modelVersion,
            timestamp: block.timestamp
        });
        emit RecordCreated(recordId, msg.sender, originalHash, modelVersion, block.timestamp);
        return recordId;
    }

    function getRecord(uint256 recordId) public view returns (ReconRecord memory) {
        return records[recordId];
    }

    function verifyHash(uint256 recordId, uint8 step, bytes32 hashToVerify) public view returns (bool) {
        ReconRecord memory r = records[recordId];
        if (step == 0) return r.originalHash == hashToVerify;
        if (step == 1) return r.step1Hash == hashToVerify;
        if (step == 2) return r.step2Hash == hashToVerify;
        if (step == 3) return r.step3Hash == hashToVerify;
        return false;
    }
}
