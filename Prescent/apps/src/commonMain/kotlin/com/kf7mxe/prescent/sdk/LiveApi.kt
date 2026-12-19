package com.kf7mxe.prescent.sdk

import com.lightningkite.lightningserver.HttpMethod
import com.lightningkite.lightningserver.typed.Fetcher
import com.lightningkite.lightningserver.typed.RequestMetadata
import kotlinx.serialization.ContextualSerializer
import kotlinx.serialization.builtins.*
import kotlinx.serialization.ExperimentalSerializationApi

@OptIn(ExperimentalSerializationApi::class)
class LiveApi(val fetcher: Fetcher) : Api {
	override fun withMetadata(block: suspend RequestMetadata.() -> Unit): LiveApi =
		LiveApi(fetcher.withMetadata(block))

	override val appRelease = com.lightningkite.lightningserver.typed.LiveClientModelRestEndpoints(fetcher, "app-releases", com.kf7mxe.prescent.AppRelease.serializer(), com.kf7mxe.prescent.AppRelease.ID.serializer())

	inner class LiveFcmTokenApi : Api.FcmTokenApi, com.lightningkite.lightningserver.typed.ClientModelRestEndpoints<com.kf7mxe.prescent.FcmToken, com.kf7mxe.prescent.FcmToken.ID> by com.lightningkite.lightningserver.typed.LiveClientModelRestEndpoints(fetcher, "fcmTokens", com.kf7mxe.prescent.FcmToken.serializer(), com.kf7mxe.prescent.FcmToken.ID.serializer()) {
		override suspend fun registerToken(input: com.kf7mxe.prescent.FcmToken.ID): com.lightningkite.services.database.EntryChange<com.kf7mxe.prescent.FcmToken> =
			fetcher("fcmTokens/register", HttpMethod.POST, com.kf7mxe.prescent.FcmToken.ID.serializer(), input, com.lightningkite.services.database.EntryChange.serializer(com.kf7mxe.prescent.FcmToken.serializer()))
		override suspend fun testInAppNotifications(id: com.kf7mxe.prescent.FcmToken.ID): kotlin.String =
			fetcher("fcmTokens/${fetcher.url(id, com.kf7mxe.prescent.FcmToken.ID.serializer())}/test", HttpMethod.POST, kotlin.Unit.serializer(), kotlin.Unit, kotlin.String.serializer())
		override suspend fun clearToken(id: com.kf7mxe.prescent.FcmToken.ID): kotlin.Boolean =
			fetcher("fcmTokens/${fetcher.url(id, com.kf7mxe.prescent.FcmToken.ID.serializer())}/clear", HttpMethod.POST, kotlin.Unit.serializer(), kotlin.Unit, kotlin.Boolean.serializer())
	}
	override val fcmToken = LiveFcmTokenApi()

	override val globalUpload = com.lightningkite.lightningserver.files.LiveClientFileUploadEndpoints(fetcher, "upload-early", )

	override val membership = com.lightningkite.lightningserver.typed.LiveClientModelRestEndpoints(fetcher, "memberships", com.kf7mxe.prescent.Membership.serializer(), com.kf7mxe.prescent.Membership.ID.serializer())

	inner class LiveMetaApi : Api.MetaApi {
		override suspend fun getServerHealth(): com.lightningkite.lightningserver.typed.ServerHealth =
			fetcher("meta/health", HttpMethod.GET, kotlin.Unit.serializer(), kotlin.Unit, com.lightningkite.lightningserver.typed.ServerHealth.serializer())
		override suspend fun bulkRequest(input: Map<String, com.lightningkite.lightningserver.typed.BulkRequest>): Map<String, com.lightningkite.lightningserver.typed.BulkResponse> =
			fetcher("meta/bulk", HttpMethod.POST, MapSerializer(String.serializer(), com.lightningkite.lightningserver.typed.BulkRequest.serializer()), input, MapSerializer(String.serializer(), com.lightningkite.lightningserver.typed.BulkResponse.serializer()))
	}
	override val meta = LiveMetaApi()

	override val organization = com.lightningkite.lightningserver.typed.LiveClientModelRestEndpoints(fetcher, "organizations", com.kf7mxe.prescent.Organization.serializer(), com.kf7mxe.prescent.Organization.ID.serializer())

	override val user = com.lightningkite.lightningserver.typed.LiveClientModelRestEndpointsAndUpdatesWebSocket(fetcher, "users/rest", com.kf7mxe.prescent.User.serializer(), com.kf7mxe.prescent.User.ID.serializer())

	inner class LiveUserAuthApi : Api.UserAuthApi, com.lightningkite.lightningserver.sessions.proofs.AuthClientEndpoints<com.kf7mxe.prescent.User, com.kf7mxe.prescent.User.ID> by com.lightningkite.lightningserver.sessions.proofs.LiveAuthClientEndpoints(fetcher, "auth/session", com.kf7mxe.prescent.User.serializer(), com.kf7mxe.prescent.User.ID.serializer()), com.lightningkite.lightningserver.typed.ClientModelRestEndpoints<com.lightningkite.lightningserver.sessions.Session<com.kf7mxe.prescent.User, com.kf7mxe.prescent.User.ID>, kotlin.uuid.Uuid> by com.lightningkite.lightningserver.typed.LiveClientModelRestEndpoints(fetcher, "auth/session/sessions", com.lightningkite.lightningserver.sessions.Session.serializer(com.kf7mxe.prescent.User.serializer(), com.kf7mxe.prescent.User.ID.serializer()), kotlin.uuid.Uuid.serializer()) {

		override val backupCode = com.lightningkite.lightningserver.sessions.proofs.LiveProofClientEndpoints.BackupCode(fetcher, "auth/proof/backup-codes", )

		inner class LiveEmailApi : Api.UserAuthApi.EmailApi, com.lightningkite.lightningserver.sessions.proofs.ProofClientEndpoints.Email by com.lightningkite.lightningserver.sessions.proofs.LiveProofClientEndpoints.Email(fetcher, "auth/proof/email", ) {
			override suspend fun verifyNewEmail(input: com.lightningkite.services.data.EmailAddress): kotlin.String =
				fetcher("auth/proof/email/verify-new-email", HttpMethod.POST, com.lightningkite.services.data.EmailAddress.serializer(), input, kotlin.String.serializer())
		}
		override val email = LiveEmailApi()

		inner class LivePasswordProof : Api.UserAuthApi.PasswordProof, com.lightningkite.lightningserver.sessions.proofs.ProofClientEndpoints.Password by com.lightningkite.lightningserver.sessions.proofs.LiveProofClientEndpoints.Password(fetcher, "auth/proof/password", ), com.lightningkite.lightningserver.typed.ClientModelRestEndpoints<com.lightningkite.lightningserver.sessions.PasswordSecret, kotlin.uuid.Uuid> by com.lightningkite.lightningserver.typed.LiveClientModelRestEndpoints(fetcher, "auth/proof/password/secrets", com.lightningkite.lightningserver.sessions.PasswordSecret.serializer(), kotlin.uuid.Uuid.serializer()) {
		}
		override val password = LivePasswordProof()

		inner class LiveTimeBasedOTPProof : Api.UserAuthApi.TimeBasedOTPProof, com.lightningkite.lightningserver.sessions.proofs.ProofClientEndpoints.TimeBasedOTP by com.lightningkite.lightningserver.sessions.proofs.LiveProofClientEndpoints.TimeBasedOTP(fetcher, "auth/proof/totp", ), com.lightningkite.lightningserver.typed.ClientModelRestEndpoints<com.lightningkite.lightningserver.sessions.TotpSecret, kotlin.uuid.Uuid> by com.lightningkite.lightningserver.typed.LiveClientModelRestEndpoints(fetcher, "auth/proof/totp/secrets", com.lightningkite.lightningserver.sessions.TotpSecret.serializer(), kotlin.uuid.Uuid.serializer()) {
		}
		override val totp = LiveTimeBasedOTPProof()
	}
	override val userAuth = LiveUserAuthApi()
}
